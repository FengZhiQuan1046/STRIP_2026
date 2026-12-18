#!/usr/bin/env python3
"""Measure actual attention rows and output-message magnitudes for formatting queries."""
import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import sys
import textwrap
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.npz_storage import npz_path

MODELS = ['Qwen3-4B', 'Qwen3-8B', 'Qwen3-14B']
INPUTS = ROOT / 'preliminary/results/20261209_202934_input_token_projection_sigma_neutral_v1'
CATEGORIES = ROOT / 'preliminary/results/20261210_010448_input_token_category_depth_v1'
GROUPS = [('self', 'Exact query position', '#d62728'),
          ('other_newline', 'Other newline positions', '#1f77b4'),
          ('other_colon', 'Other colon positions', '#ff7f0e'),
          ('remaining', 'All remaining positions', '#2ca02c')]
CATS = [('all_input', 'All visible tokens'), ('verbs', 'Verbs'), ('subjects', 'Subject head'),
        ('objects', 'Object head'), ('adjectives', 'Adjectives'),
        ('high_tfidf', 'High TF-IDF words'), ('formatting_tokens', 'Formatting tokens')]


def read(path):
    return json.loads(Path(path).read_text())


def save(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + path.name + '.tmp')
    temp.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def display(text):
    return text.replace('\n', '[NL]').replace(' ', '[SP]')


def finish(fig, path, notes, title=None):
    width, height = fig.get_size_inches()
    wrapped = []
    for note in notes:
        lines = textwrap.wrap(note, width=int(width * 10.5))
        wrapped.extend([('• ' if i == 0 else '  ') + line for i, line in enumerate(lines)])
    footer = 0.35 + 0.23 * len(wrapped)
    total = height + footer
    fig.set_size_inches(width, total)
    fig.set_layout_engine('constrained', rect=(0, footer / total, 1, 1 - footer / total))
    for index, line in enumerate(wrapped):
        fig.text(.025, (footer - .12 - .23 * index) / total, line, fontsize=9, va='top')
    if title:
        fig.suptitle(title, fontsize=14)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


@torch.inference_mode()
def capture(name, out, device):
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    data = read(INPUTS / name / 'inputs.json')
    doc = data['documents'][data['fixed_index']]
    selections = read(CATEGORIES / name / 'category_selections.json')
    tokens = doc['token_strings']
    queries = [i for i,t in enumerate(tokens) if '\n' in t or t == ':']
    qtypes = ['newline' if '\n' in tokens[q] else 'colon' for q in queries]
    metadata = dict(model=name, case_id=doc['id'], full_prompt=doc['text'], input_ids=doc['input_ids'],
                    tokens=[dict(position=i, token_id=doc['input_ids'][i], text=t, label=display(t)) for i,t in enumerate(tokens)],
                    queries=[dict(position=q, type=kind, label=display(tokens[q])) for q,kind in zip(queries,qtypes)],
                    categories={key: selections[key] for key,_ in CATS},
                    newline_scope='All newline-containing input tokens, including the combined question-mark/newline token.')
    snapshot = snapshot_download('Qwen/' + name, cache_dir=str(ROOT.parent/'cache'), local_files_only=True)
    metadata['checkpoint_revision'] = Path(snapshot).name
    save(folder / 'input_and_categories.json', metadata)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    assert tokenizer.encode(doc['text'], add_special_tokens=False) == doc['input_ids']
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
                 torch_dtype=torch.bfloat16, attn_implementation='eager').eval().to(device)
    values, pre_outputs, handles = {}, {}, []
    layers = model.model.layers
    for index, layer in enumerate(layers):
        def value_hook(module, args, result, index=index):
            values[index] = result.detach().float().cpu()[0]
        def output_hook(module, args, index=index):
            pre_outputs[index] = args[0].detach().float().cpu()[0, queries]
        handles.append(layer.self_attn.v_proj.register_forward_hook(value_hook))
        handles.append(layer.self_attn.o_proj.register_forward_pre_hook(output_hook))
    ids = torch.tensor([doc['input_ids']], device=device)
    try:
        result = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       output_attentions=True, use_cache=False, return_dict=True)
        assert result.attentions is not None and len(result.attentions) == len(layers)
        attention = np.stack([a[0].float().cpu().numpy() for a in result.attentions])
    finally:
        for handle in handles:
            handle.remove()
    del result
    n = len(tokens)
    row_error = float(np.abs(attention.sum(-1) - 1).max())
    future = np.triu(np.ones((n,n), bool), 1)
    future_max = float(np.abs(attention[..., future]).max())
    assert row_error < .02 and future_max < 1e-6, (row_error, future_max)
    # BF16 attention is renormalized in FP32 solely to remove row-sum roundoff in shares.
    normalized = attention / attention.sum(-1, keepdims=True)
    mean_attention = normalized.mean(1)[:, queries, :]
    norm_rows, reconstruction = [], []
    for index, layer in enumerate(layers):
        a = torch.as_tensor(attention[index][:, queries, :], device=device)  # H,Q,K
        heads = a.shape[0]
        head_dim = model.config.head_dim
        kv_heads = values[index].shape[-1] // head_dim
        v = values[index].reshape(n, kv_heads, head_dim).repeat_interleave(heads//kv_heads, dim=1).to(device)
        messages = (a.permute(1,2,0)[...,None] * v[None,:,:,:]).reshape(len(queries),n,-1)
        # Each source's contribution through the actual attention output projection.
        projected = torch.nn.functional.linear(messages, layer.self_attn.o_proj.weight.float(), bias=None)
        norms = projected.norm(dim=-1).cpu().numpy()
        norm_rows.append(norms)
        expected = pre_outputs[index].to(device)
        error = ((messages.sum(1) - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-12)).max().item()
        reconstruction.append(error)
        assert error < .03, (name, index, error)
        del messages, projected, a, v, expected
    norms = np.stack(norm_rows)
    norm_share = norms / norms.sum(-1, keepdims=True)
    assert np.all(norms.sum(-1) > 0)
    np.savez_compressed(npz_path(folder / 'attention_raw.npz'), attention=attention,
                        mean_attention=mean_attention, output_message_norm=norms,
                        output_message_norm_share=norm_share, value_projection=np.stack([values[i].numpy() for i in range(len(layers))]),
                        input_ids=np.array(doc['input_ids']), query_positions=np.array(queries),
                        pre_output_relative_errors=np.array(reconstruction))
    checks = dict(raw_attention_row_sum_max_error=row_error, forbidden_future_attention_max=future_max,
                  pre_output_reconstruction_max_relative_error=max(reconstruction), layers=len(layers),
                  attention_heads=int(attention.shape[1]), tokens=n, queries=len(queries),
                  raw_attention_normalization='Each head/query row is renormalized in FP32 before head averaging; raw BF16-derived probabilities retained.',
                  message_metric='Normalize the per-source L2 norm after W_o across sources. This is a magnitude proxy, not additive explained energy or a causal effect.')
    save(folder / 'checks.json', checks)
    del model, values, pre_outputs, layer, layers, ids
    gc.collect()
    torch.cuda.empty_cache()
    rows, categories = [], []
    nl = np.array(['\n' in t for t in tokens])
    colon = np.array([t == ':' for t in tokens])
    assert not (nl & colon).any()
    for metric, matrix in [('attention', mean_attention), ('message_norm', norm_share)]:
        for li in range(len(matrix)):
            for qi,(q,kind) in enumerate(zip(queries,qtypes)):
                vec = matrix[li,qi]
                eligible = np.arange(n) <= q
                own = np.arange(n) == q
                masks = [own, nl & ~own, colon & ~own, ~(own | nl | colon)]
                shares = [float(vec[mask].sum()) for mask in masks]
                assert abs(sum(shares)-1) < 1e-5
                for (key,_,_), share, mask in zip(GROUPS, shares, masks):
                    count = int((mask & eligible).sum())
                    rows.append(dict(model=name,metric=metric,layer=li,query_position=q,query_type=kind,
                                     source_group=key,source_count=count,mass=share,
                                     per_token_mean=share/count if count else None))
                for key,_ in CATS:
                    selected = np.array(selections[key]['position_weights']) > 0
                    mask = selected & eligible
                    count = int(mask.sum())
                    mass = float(vec[mask].sum())
                    categories.append(dict(model=name,metric=metric,layer=li,query_position=q,query_type=kind,
                                          category=key,visible_source_tokens=count,mass=mass,
                                          per_token_mean=mass/count if count else None))
    pd.DataFrame(rows).to_csv(folder/'per_query_source_groups.csv',index=False)
    pd.DataFrame(categories).to_csv(folder/'per_query_category_means.csv',index=False)
    draw_rows(folder, metadata, mean_attention, norm_share)
    save(folder/'status.json',dict(state='complete',**checks))
    print(name, 'attention capture, exact-row plots and checks complete',flush=True)


def draw_rows(folder, metadata, attention, norms):
    tokens = metadata['tokens']
    for qi, query in enumerate(metadata['queries']):
        q = query['position']
        fig, axes = plt.subplots(1,2,figsize=(16,4.5))
        layers = sorted(set(np.linspace(0,len(attention)-1,5,dtype=int)))
        labels = [f'p{k}: {tokens[k]["label"]}' for k in range(q+1)]
        for axis, matrix, name in zip(axes,[attention,norms],['Attention probability','Output-message norm share']):
            for li in layers:
                axis.plot(range(q+1),matrix[li,qi,:q+1]*100,'.-',label=f'Layer {li}')
            axis.set(xlabel='Causally visible source position and decoded token',ylabel=name+' (%)')
            axis.set_xticks(range(q+1),labels,rotation=75,ha='right',fontsize=7)
            axis.legend(ncols=2,fontsize=8)
            axis.grid(alpha=.2)
        dest=folder/'rows'/f'query_p{q:02d}_{query["type"]}'
        finish(fig,dest/'attention_row.png',[
            f'Query is actual input position p{q}, token {query["label"]}. Each curve names its zero-based attention layer; five representative layers are shown.',
            'X enumerates source/key positions up to the query. Future positions are causally masked and are excluded; repeated tokens remain separate positions.',
            'Left Y is head-mean attention probability. Right Y normalizes per-source output-message L2 norms after the real W_o; vector cancellation is not represented by these norm shares.',
            'All layers and individual heads are retained in the central NPZ. No token was removed and no causal attribution is claimed.'],
            title=f'{metadata["model"]} | query p{q}: {query["label"]} | actual attention row')
        fig, axis=plt.subplots(figsize=(12,4))
        for key,label,color in GROUPS:
            df=pd.read_csv(folder/'per_query_source_groups.csv')
            d=df[df.metric.eq('attention') & df.query_position.eq(q) & df.source_group.eq(key)]
            axis.plot(d.layer,d.mass*100,'.-',color=color,label=label)
        axis.set(xlabel='Attention layer index (0 = first)',ylabel='Attention mass (%)',ylim=(0,100))
        axis.legend(ncols=2,fontsize=8); axis.grid(alpha=.2)
        finish(fig,dest/'source_groups_by_layer.png',[
            'Each point is a head-mean attention row from one real model layer, without smoothing. X is layer index; Y is source-group probability mass.',
            'Exact query position = self. Other newline/colon positions exclude self. Remaining positions exclude all three groups. The four lines sum to 100% in every layer.',
            'Newline includes the combined question-mark/newline token. These are attention probabilities, not causal information fractions.'],
            title=f'{metadata["model"]} | query p{q}: {query["label"]} | self versus other source tokens')


def aggregate(out):
    sources=[]; categories=[]
    for name in MODELS:
        if (out/name/'per_query_source_groups.csv').exists():
            sources.append(pd.read_csv(out/name/'per_query_source_groups.csv'))
            categories.append(pd.read_csv(out/name/'per_query_category_means.csv'))
    if not sources:
        return
    src=pd.concat(sources,ignore_index=True); cats=pd.concat(categories,ignore_index=True)
    group_mean=src.groupby(['model','metric','query_type','layer','source_group'],as_index=False).agg(mass=('mass','mean'),per_token_mean=('per_token_mean','mean'),queries=('query_position','nunique'))
    category_mean=cats.groupby(['model','metric','query_type','layer','category'],as_index=False).agg(mass=('mass','mean'),per_token_mean=('per_token_mean','mean'),supported_queries=('per_token_mean','count'),queries=('query_position','nunique'),mean_visible_tokens=('visible_source_tokens','mean'))
    group_mean.to_csv(out/'source_groups_by_layer.csv',index=False)
    category_mean.to_csv(out/'category_means_by_layer.csv',index=False)
    src.groupby(['model','metric','query_type','source_group'],as_index=False)[['mass','per_token_mean']].mean().to_csv(out/'source_group_summary.csv',index=False)
    cats.groupby(['model','metric','query_type','category'],as_index=False)[['mass','per_token_mean','visible_source_tokens']].mean().to_csv(out/'category_summary.csv',index=False)
    for metric in ['attention','message_norm']:
        for mode in ['groups','category_mass','category_per_token']:
            fig,axes=plt.subplots(2,3,figsize=(18,8),sharey=True)
            for col,name in enumerate(MODELS):
                for row,kind in enumerate(['newline','colon']):
                    axis=axes[row,col]
                    if mode=='groups':
                        sub=group_mean[group_mean.model.eq(name)&group_mean.metric.eq(metric)&group_mean.query_type.eq(kind)]
                        for key,label,color in GROUPS:
                            d=sub[sub.source_group.eq(key)]
                            axis.plot(d.layer,d.mass*100,'.-',label=label,color=color)
                    else:
                        sub=category_mean[category_mean.model.eq(name)&category_mean.metric.eq(metric)&category_mean.query_type.eq(kind)]
                        field='mass' if mode=='category_mass' else 'per_token_mean'
                        for key,label in CATS:
                            d=sub[sub.category.eq(key)]
                            axis.plot(d.layer,d[field]*100,'.-',label=label)
                    axis.set(title=f'{name} | {kind} queries',xlabel='Attention layer index (0 = first)',ylabel='Source mass (%)' if mode!='category_per_token' else 'Mean mass per visible source token (%)')
                    axis.set_ylim(bottom=0); axis.grid(alpha=.2)
                    if not sub.empty: axis.legend(fontsize=7,ncols=2)
            finish(fig,out/f'{metric}_{mode}_by_layer.png',[
                'Columns are models; top row averages all newline-containing queries, bottom row averages colon queries. Each actual layer is plotted without smoothing.',
                'Groups: self, other newline, other colon and remaining sources are disjoint and sum to 100%. Category curves overlap and must not be summed.',
                'Each query uses only source positions k <= q. Category mass sums those positions; per-token mean divides by their count. Empty categories are missing, not zero, in per-token means.',
                'All visible tokens is the uniform per-BPE-position reference. Verbs = protects/getting/bumped; subject = main-clause system; object = brain; adjectives occur in answer choices.',
                'High TF-IDF uses the previously fixed keyword membership, with equal weight per visible BPE source token here. Formatting includes labels, punctuation, Answer:, and line breaks.',
                'Attention uses FP32-renormalized BF16 probabilities averaged over heads. Message norm uses per-source ||W_o concat_h(A_h V_h)|| normalized over sources; it is a magnitude diagnostic.',
                'Curves describe one fixed ARC prompt, not task-wide generalization or counterfactual causality. Source counts and all individual query rows are preserved.'],
                title=f'{metric}: {mode.replace("_"," ")} across attention layers')
    summary_figure(out,src,cats)
    query_category_analysis(out)
    report(out)


def query_category_analysis(out):
    """Compare receiver categories too; reuse all original attention rows on CPU."""
    all_rows=[]; token_rows=[]
    query_cats=[('newline','Newline queries'),('colon','Colon queries'),*CATS]
    for name in MODELS:
        folder=out/name
        if not (folder/'input_and_categories.json').exists():
            continue
        metadata=read(folder/'input_and_categories.json')
        path=npz_path(folder/'attention_raw.npz')
        if not path.exists():
            continue
        with np.load(path) as raw:
            a=raw['attention'].astype(np.float64)
            mean=(a/a.sum(-1,keepdims=True)).mean(1)
            message=raw['output_message_norm_share']
        tokens=metadata['tokens']; n=len(tokens)
        nl=np.array(['\n' in token['text'] for token in tokens]); colon=np.array([token['text']==':' for token in tokens])
        for key,label in query_cats:
            mask=(nl if key=='newline' else colon if key=='colon'
                  else np.array(metadata['categories'][key]['position_weights'])>0)
            queries=np.flatnonzero(mask)
            for li in range(len(mean)):
                values={key:[] for key,_,_ in GROUPS}
                for q in queries:
                    own=np.arange(n)==q
                    masks=[own,nl & ~own,colon & ~own,~(own|nl|colon)]
                    for (group,_,_), source_mask in zip(GROUPS,masks):
                        values[group].append(float(mean[li,q,source_mask].sum()))
                for group,_,_ in GROUPS:
                    all_rows.append(dict(model=name,layer=li,query_category=key,query_label=label,
                                         queries=len(queries),source_group=group,mass=float(np.mean(values[group]))))
        # Per-source means retain both all-query and visible-only denominators.
        for metric,matrix in [('attention',mean[:,[q['position'] for q in metadata['queries']],:]),('message_norm',message)]:
            for kind in ['newline','colon']:
                which=[i for i,q in enumerate(metadata['queries']) if q['type']==kind]
                qpos=np.array([metadata['queries'][i]['position'] for i in which])
                for li in range(len(matrix)):
                    for k,token in enumerate(tokens):
                        visible=qpos>=k
                        token_rows.append(dict(model=name,metric=metric,layer=li,query_type=kind,
                                               source_position=k,token_id=token['token_id'],token_label=token['label'],
                                               queries=len(which),visible_queries=int(visible.sum()),
                                               mean_mass_all_queries=float(matrix[li,which,k].mean()),
                                               mean_mass_visible_queries=float(matrix[li,np.array(which)[visible],k].mean()) if visible.any() else None))
    df=pd.DataFrame(all_rows)
    df.to_csv(out/'query_category_source_groups_by_layer.csv',index=False)
    summary=df.groupby(['model','query_category','query_label','source_group'],as_index=False).agg(mass=('mass','mean'),queries=('queries','first'))
    summary.to_csv(out/'query_category_source_summary.csv',index=False)
    tokens=pd.DataFrame(token_rows)
    tokens.to_csv(out/'per_source_token_means_by_layer.csv',index=False)
    tokens.groupby(['model','metric','query_type','source_position','token_id','token_label'],as_index=False)[['mean_mass_all_queries','mean_mass_visible_queries','visible_queries']].mean().to_csv(out/'per_source_token_summary.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(19,7),sharex=True)
    for axis,name in zip(axes,MODELS):
        bottom=np.zeros(len(query_cats))
        for group,label,color in GROUPS:
            values=[]
            for key,_ in query_cats:
                d=summary[summary.model.eq(name)&summary.query_category.eq(key)&summary.source_group.eq(group)]
                values.append(float(d.mass.iloc[0])*100 if not d.empty else 0)
            axis.barh(range(len(query_cats)),values,left=bottom,color=color,label=label)
            bottom+=np.array(values)
        axis.set(yticks=range(len(query_cats)),yticklabels=[label for _,label in query_cats],
                 xlabel='Attention source-group mass (%)',xlim=(0,100),title=name)
        axis.invert_yaxis(); axis.legend(fontsize=7,ncols=2,loc='upper center',bbox_to_anchor=(.5,-.1))
    notes=[
        'Here categories select QUERY positions: which tokens receive the attention output. This is separate from the source-category comparison in attention_summary.png.',
        'X is attention probability mass, averaging heads, selected query positions uniformly, and then layers equally. Every horizontal bar sums to 100%.',
        'Red = each query attending to its own exact position. Blue = other newline-containing positions. Orange = other colon positions. Green = all remaining sources.',
        'All visible tokens in this receiver comparison means all 37 input QUERY positions, not the per-source-token baseline. Each selected BPE query occurrence has equal weight.',
        'Query groups overlap: format includes newline/colon, and high TF-IDF includes selected content words. Their separate bars must not be added.',
        'All per-layer source curves are saved separately for each query category. Actual attention does not identify ultimate semantic origin or prove a causal effect.']
    finish(fig,out/'query_category_source_comparison.png',notes,
           title='Do newline, colon and content-token queries attend to themselves or other positions?')
    for key,label in query_cats:
        fig,axes=plt.subplots(1,3,figsize=(17,4),sharey=True)
        for axis,name in zip(axes,MODELS):
            sub=df[df.model.eq(name)&df.query_category.eq(key)]
            for group,group_label,color in GROUPS:
                d=sub[sub.source_group.eq(group)]
                axis.plot(d.layer,d.mass*100,'.-',label=group_label,color=color)
            axis.set(title=name,xlabel='Attention layer index (0 = first)',ylabel='Attention source mass (%)',ylim=(0,100))
            axis.legend(fontsize=7,ncols=2); axis.grid(alpha=.2)
        finish(fig,out/'query_categories'/f'{key}_source_groups_by_layer.png',notes[:3]+[
            f'Query category is {label}. Every model layer is plotted without smoothing; query membership is fixed from the original prompt annotation.',
            'All source positions must precede or equal the query. No attention row, MLP, or residual path is ablated.'],
            title=f'{label}: self versus other sources across attention layers')


def summary_figure(out,src,cats):
    fig,axes=plt.subplots(3,3,figsize=(20,13))
    src=src[src.metric.eq('attention')]
    cats=cats[cats.metric.eq('attention')]
    for row,name in enumerate(MODELS):
        a,b,c=axes[row]
        for yi,kind in enumerate(['newline','colon']):
            d=src[src.model.eq(name)&src.query_type.eq(kind)].groupby('source_group').mass.mean()
            left=0
            for key,label,color in GROUPS:
                val=float(d.get(key,0))*100
                a.barh(yi,val,left=left,color=color,label=label if yi==0 else None)
                if val>=6: a.text(left+val/2,yi,f'{val:.1f}%',ha='center',va='center',fontsize=8,color='white')
                left+=val
        a.set(yticks=[0,1],yticklabels=['Newline queries','Colon queries'],xlim=(0,100),xlabel='Source-group attention mass (%)',title=f'{name} | source composition')
        a.legend(fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.20),ncols=2)
        for axis,field,title in [(b,'mass','Category total attention'),(c,'per_token_mean','Average per visible source token')]:
            for shift,kind,color in [(-.18,'newline','#4063ad'),(.18,'colon','#e8862a')]:
                d=cats[cats.model.eq(name)&cats.query_type.eq(kind)].groupby('category')[field].mean()
                axis.barh(np.arange(len(CATS))+shift,[d.get(key,np.nan)*100 for key,_ in CATS],height=.33,color=color,label=kind.title()+' queries')
            axis.set(yticks=range(len(CATS)),yticklabels=[label for _,label in CATS],xlabel='Attention mass (%)' if field=='mass' else 'Mean attention per token (%)',title=f'{name} | {title}')
            axis.invert_yaxis(); axis.legend(fontsize=7); axis.grid(axis='x',alpha=.2)
    finish(fig,out/'attention_summary.png',[
        'Rows are Qwen3-4B/8B/14B. All bars average query positions within type and then model layers equally. The input has 5 newline-containing and 5 colon query positions.',
        'Left: four disjoint source groups sum to 100%. Red = the exact query/self position; blue = all other newline positions; orange = all other colon positions; green = remaining positions.',
        'Middle/right: blue bars are newline queries and orange bars are colon queries. Category totals overlap; they are comparisons, not a partition.',
        'Middle X sums category attention. Right X divides category mass by the number of causally visible selected BPE positions for each query, then averages; it controls for category size.',
        'Subject/object are main-clause head tokens. High TF-IDF reuses fixed keyword membership. Format tokens include newline, colon, labels, and Answer:. Each source occurrence is counted separately.',
        'Categories absent from a query prefix have zero total mass but undefined per-token means and are omitted only from those per-token averages. Raw CSVs retain counts.',
        'These are actual attention probabilities from the original base checkpoints, with no LoRA and no generation. They do not establish causal information flow or safe pruning.'],
        title='Where do newline and colon queries attend? Source composition and category averages')


def report(out):
    rows=['# Attention sources of newline and colon query positions','',
          'This experiment runs the original Qwen3-4B/8B/14B base checkpoints with eager attention on the same fixed 37-token ARC prompt. It is a new actual-attention measurement, not a reuse of static DEU embedding projections. No LoRA is attached and no weights are trained.','',
          '![Combined summary](attention_summary.png)','',
          '![Self versus other sources, every layer](attention_groups_by_layer.png)','',
          '![Category averages per token, every layer](attention_category_per_token_by_layer.png)','',
          '![Comparing receiver/query categories](query_category_source_comparison.png)','',
          '## Definitions','',
          r'$a_{\ell qk}=H^{-1}\sum_h A_{\ell hqk}$. Each BF16-derived attention row is normalized in FP32 before averaging heads. Only positions $k\le q$ are eligible.', '',
          r'$M_{\ell q}(G)=\sum_{k\in G,k\le q}a_{\ell qk}$ and $\bar a_{\ell q}(G)=M_{\ell q}(G)/|G\cap\{0,\ldots,q\}|$. Empty groups have missing per-token means. Categories intentionally overlap.', '',
          r'As a value/output sensitivity diagnostic, $c_{\ell qk}=W_{o,\ell}\operatorname{concat}_h(A_{\ell hqk}V_{\ell hk})$ and $r_{\ell qk}=\|c_{\ell qk}\|_2/\sum_j\|c_{\ell qj}\|_2$. Message norms are not additive explained energy because the vectors can cancel. The output-projection bias is excluded from source messages.', '',
          'The four source groups are the exact self/query position, all other newline-containing positions, all other colon positions, and all remaining positions. Newline includes the combined question-mark/newline token; exact token IDs and positions are saved.','',
          'Per-token averages use uniform visible BPE source positions, not TF-IDF score weights or word-balanced piece weights. High TF-IDF membership and manual grammatical annotations are inherited unchanged from the earlier fixed-input category experiment. All-input per-token attention equals 1/(q+1) for each normalized attention row.','',
          '## Models and per-query figures','']
    for name in MODELS:
        folder=out/name
        if not (folder/'status.json').exists():
            rows.append(f'- {name}: pending.'); continue
        checks=read(folder/'checks.json')
        rows.append(f'- {name}: {checks["layers"]} layers, {checks["queries"]} query rows. [Checks]({name}/checks.json), [exact input and memberships]({name}/input_and_categories.json).')
        for q in read(folder/'input_and_categories.json')['queries']:
            prefix=f'{name}/rows/query_p{q["position"]:02d}_{q["type"]}'
            rows.append(f'  - Query p{q["position"]}, {q["label"]}: [attention row]({prefix}/attention_row.png), [all-layer source curves]({prefix}/source_groups_by_layer.png).')
    rows += ['', '## Raw results and limits','',
             '`source_groups_by_layer.csv`, `category_means_by_layer.csv`, `source_group_summary.csv`, and `category_summary.csv` preserve aggregates. Per-model CSVs retain every query/layer/group and visible source count. Individual-head attention, values and message norms use central ignored NPZ storage. The six metric-specific curve figures compare source totals and per-token averages.','',
             '`per_source_token_means_by_layer.csv` and `per_source_token_summary.csv` retain every individual source position, with all-query and visible-only denominators. `query_category_source_groups_by_layer.csv` and `query_category_source_summary.csv` instead select receiver/query categories, comparing newline/colon with all tokens, verbs, subject/object heads, adjectives, high-TF-IDF and formatting queries. Separate all-layer line plots are in `query_categories/`.','',
             'Attention probabilities and output-message magnitudes do not measure mutual information, token-removal effects, or a causal fraction of an output. Attention includes contextualized value vectors, so a source position can itself contain information from earlier tokens. This is a one-block direct-source accounting, not a decomposition of ultimate semantic origin across all residual/MLP paths. No attention-rollout or causal tracing claim is made.','',
             'Only one fixed prompt is evaluated. Model sizes and grammatical labels must not be generalized to all inputs from these curves. Existing GPU1 jobs are not stopped.']
    (out/'report.md').write_text('\n'.join(rows)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'preliminary/results'/
                        (datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S')+'_format_token_attention_v1'))
    parser.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    parser.add_argument('--plot_only',action='store_true',help='Reaggregate cached raw attention without loading any model.')
    args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(8)
    if args.plot_only:
        aggregate(args.out)
        return
    for name in args.models:
        save(args.out/'status.json',dict(state='running',model=name,device='physical GPU1'))
        capture(name,args.out,'cuda:0')
        aggregate(args.out)
    save(args.out/'status.json',dict(state='complete',models=args.models))
    (args.out/'report_complete').touch()


if __name__=='__main__':
    main()

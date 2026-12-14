#!/usr/bin/env python3
"""Extend cached actual-attention analysis to A/B/C/D/Answer query positions."""
import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
from safetensors import safe_open

from analyze_format_token_attention import ROOT, MODELS, CATS, read, save, finish, plt, npz_path

SOURCE = ROOT / 'preliminary/results/20261211_012631_format_token_attention_v1'
GROUPS = [('self','Exact query position','#d62728'),
          ('newline','Newline positions','#1f77b4'),
          ('colon','Colon positions','#ff7f0e'),
          ('other_format','Other format positions','#9467bd'),
          ('first_position','First input position','#8c564b'),
          ('other_lexical','Remaining lexical positions','#2ca02c')]
QUERY_SET = 'other_format'
TARGETS = ['A','B','C','D','Answer']
TARGET_LABELS = ['p10 A','p17 B','p23 C','p29 D','p35 Answer']
PROFILE_TITLE = 'A/B/C/D/Answer'


def configure_query_set(kind):
    global QUERY_SET, TARGETS, TARGET_LABELS, PROFILE_TITLE, GROUPS
    QUERY_SET = kind
    if kind == 'the':
        TARGETS = [f'p{p:02d}_the' for p in [4,12,19,25,31]]
        TARGET_LABELS = [f'p{p:02d} [SP]the' for p in [4,12,19,25,31]]
        PROFILE_TITLE = 'the at five distinct positions'
        GROUPS = GROUPS[:-1] + [('other_the','Other the positions','#17becf'),GROUPS[-1]]


def query_name(position, text):
    return f'p{position:02d}_the' if QUERY_SET == 'the' else text


def masks(meta,q):
    texts=[t['text'] for t in meta['tokens']]; n=len(texts)
    own=np.arange(n)==q
    newline=np.array(['\n' in t for t in texts])
    colon=np.array([t==':' for t in texts])
    formatting=np.array(meta['categories']['formatting_tokens']['position_weights'])>0
    first=np.arange(n)==0
    result=[own,newline & ~own,colon & ~own,formatting & ~(own|newline|colon),first & ~own]
    other_the=np.array([t.strip().casefold()=='the' for t in texts]) & ~own
    if QUERY_SET == 'the':
        result += [other_the,~(formatting|first|own|other_the)]
    else:
        result += [~(formatting|first|own)]
    assert np.all(np.stack(result).sum(0)==1)
    return result


@torch.inference_mode()
def run_model(name,out):
    dest=out/name; dest.mkdir(parents=True,exist_ok=True)
    meta=read(SOURCE/name/'input_and_categories.json')
    texts=[t['text'] for t in meta['tokens']]; n=len(texts)
    queries=([q for q,t in enumerate(texts) if t.strip().casefold()=='the'] if QUERY_SET=='the' else
             [q for q in meta['categories']['formatting_tokens']['selected_positions'] if '\n' not in texts[q] and texts[q]!=':'])
    assert [query_name(q,texts[q]) for q in queries]==TARGETS
    original_path=npz_path(SOURCE/name/'attention_raw.npz')
    with np.load(original_path) as raw:
        attention=raw['attention'].astype(np.float32)
        values=raw['value_projection'].astype(np.float32)
        reference_q=int(raw['query_positions'][0])
        reference_norm=raw['output_message_norm'][:,0,:]
    probability=(attention/attention.sum(-1,keepdims=True)).mean(1)[:,queries,:]
    assert np.max(np.abs(probability.sum(-1)-1))<1e-5
    future=np.triu(np.ones((n,n),bool),1)
    assert np.abs(attention[...,future]).max()==0
    snapshot=ROOT.parent/'cache'/('models--Qwen--'+name)/'snapshots'/meta['checkpoint_revision']
    index=read(snapshot/'model.safetensors.index.json')['weight_map']
    all_queries=queries+[reference_q]
    output_norm=[]; errors=[]
    # Reuse saved A and V; read only W_o weights from the same checkpoint.
    for li in range(len(attention)):
        key=f'model.layers.{li}.self_attn.o_proj.weight'
        with safe_open(snapshot/index[key],framework='pt',device='cpu') as weights:
            weight=weights.get_tensor(key).to('cuda:0',dtype=torch.float32)
        heads=attention.shape[1]; head_dim=weight.shape[1]//heads
        kv_heads=values.shape[-1]//head_dim
        v=torch.as_tensor(values[li],device='cuda:0').reshape(n,kv_heads,head_dim).repeat_interleave(heads//kv_heads,dim=1)
        a=torch.as_tensor(attention[li][:,all_queries,:],device='cuda:0')
        message=(a.permute(1,2,0)[...,None]*v[None,:,:,:]).reshape(len(all_queries),n,-1)
        norms=torch.nn.functional.linear(message,weight,bias=None).norm(dim=-1).cpu().numpy()
        error=float(np.linalg.norm(norms[-1]-reference_norm[li])/max(np.linalg.norm(reference_norm[li]),1e-12))
        assert error<1e-4,(name,li,error)
        errors.append(error); output_norm.append(norms[:-1])
        del weight,v,a,message,norms
    norm=np.stack(output_norm)
    norm_share=norm/norm.sum(-1,keepdims=True)
    torch.cuda.empty_cache(); gc.collect()
    np.savez_compressed(npz_path(dest/'derived_attention_rows.npz'),query_positions=np.array(queries),
                        attention_mean=probability,output_message_norm=norm,output_message_norm_share=norm_share)
    meta.update(queries=[dict(position=q,label=meta['tokens'][q]['label'],query_name=query_name(q,texts[q]),
                             type='the' if QUERY_SET=='the' else ('choice_label' if texts[q] in ['A','B','C','D'] else 'answer_marker')) for q in queries],
                source_experiment=str(SOURCE.relative_to(ROOT)),source_npz=str(original_path.relative_to(ROOT)),
                original_checks=read(SOURCE/name/'checks.json'))
    save(dest/'input_and_categories.json',meta)
    source_rows=[]; category_rows=[]; position_rows=[]
    for metric,matrix in [('attention',probability),('message_norm',norm_share)]:
        for li in range(len(matrix)):
            for qi,q in enumerate(queries):
                row=matrix[li,qi]; visible=np.arange(n)<=q
                for (group,label,_),selected in zip(GROUPS,masks(meta,q)):
                    count=int((selected&visible).sum()); mass=float(row[selected].sum())
                    source_rows.append(dict(model=name,metric=metric,layer=li,query_position=q,query_token=query_name(q,texts[q]),
                        source_group=group,visible_tokens=count,mass=mass,per_token_mean=mass/count if count else None))
                for key,label in CATS:
                    selected=(np.array(meta['categories'][key]['position_weights'])>0)&visible
                    count=int(selected.sum()); mass=float(row[selected].sum())
                    category_rows.append(dict(model=name,metric=metric,layer=li,query_position=q,query_token=query_name(q,texts[q]),
                        category=key,visible_tokens=count,mass=mass,per_token_mean=mass/count if count else None))
                for k,token in enumerate(meta['tokens']):
                    position_rows.append(dict(model=name,metric=metric,layer=li,query_position=q,query_token=query_name(q,texts[q]),
                        source_position=k,source_token=token['label'],causally_visible=bool(visible[k]),mass=float(row[k])))
    pd.DataFrame(source_rows).to_csv(dest/'source_groups.csv',index=False)
    pd.DataFrame(category_rows).to_csv(dest/'source_categories.csv',index=False)
    pd.DataFrame(position_rows).to_csv(dest/'every_source_position.csv',index=False)
    save(dest/'checks.json',dict(layers=len(attention),queries=queries,forbidden_future_attention_max=0,
         message_norm_reproduction_max_relative_error=max(errors),
         verification='A saved newline query is reconstructed with cached A/V and checkpoint W_o; norms match the preceding experiment.'))
    save(dest/'status.json',dict(state='complete'))
    print(name,'cached attention and output-message analysis complete',flush=True)


def notes():
    if QUERY_SET == 'the':
        return [
            'Queries are five occurrences of the exact token [SP]the (ID 279): p4 in the question; p12/p19/p25/p31 in options A/B/C/D. Each occurrence is measured separately.',
            'X is attention layer index (0 = first). Y is attention probability mass (%) or output-message norm share (%) as named in the title. Every layer is plotted without smoothing.',
            'Seven source groups are disjoint: self (red), newline including ?[NL] (blue), colon (orange), other format (purple), first position Which (brown), other the positions (cyan), remaining lexical positions (green).',
            'The seven source-group curves sum to 100%; future sources have zero mass. Other the excludes the current query position. Category curves overlap and must not be summed.',
            'Category per-token means divide by the count of visible selected BPE source positions; absent categories remain missing. High TF-IDF uses the original keyword membership without score weighting.',
            'Attention averages normalized probabilities over heads. Message shares normalize ||W_o concat_h(A_h V_h)|| across source positions; cancellation prevents interpreting them as explained energy.',
            'The five static token IDs are identical but their contextual states and visible histories differ. Sources route contextualized values; no causal token-deletion claim is made.',
            'Cached A/V and matching checkpoint W_o are reused; no full-model inference or training occurs. Different token positions are not matched controls.']
    return [
        'Queries are formatting tokens other than newline/colon: p10 A, p17 B, p23 C, p29 D, and p35 Answer in the same fixed 37-token ARC prompt.',
        'X is attention layer index (0 = first layer). Y is attention probability mass (%) or normalized output-message norm share (%) as named in the title; every layer is plotted without smoothing.',
        'Six source groups are disjoint: exact self (red), newline including ?[NL] (blue), colon (orange), other formatting/labels/Answer (purple), first input position Which (brown), and remaining lexical positions (green).',
        'The six source-group curves sum to 100%. Future sources are causally masked. Category curves instead overlap and must not be added.',
        'Per-token category averages divide by the number of visible selected BPE source positions. Empty categories are missing; repeated occurrences count separately. TF-IDF selects fixed keyword membership, without score weighting here.',
        'Attention is averaged over heads after FP32 row normalization. Message shares normalize per-source ||W_o concat_h(A_h V_h)||; vector cancellation means they are not additive explained energy.',
        'Only cached actual A/V and matching checkpoint W_o are used. There is no new full-model inference, intervention, or proof of ultimate causal information origin. Query positions have different visible histories.']


def draw(out):
    dfs=[]; cats=[]; pos=[]
    for name in MODELS:
        if (out/name/'source_groups.csv').exists():
            dfs.append(pd.read_csv(out/name/'source_groups.csv'))
            cats.append(pd.read_csv(out/name/'source_categories.csv'))
            pos.append(pd.read_csv(out/name/'every_source_position.csv'))
    data=pd.concat(dfs,ignore_index=True); category=pd.concat(cats,ignore_index=True); positions=pd.concat(pos,ignore_index=True)
    data.groupby(['model','metric','query_position','query_token','source_group'],as_index=False)[['mass','per_token_mean','visible_tokens']].mean().to_csv(out/'source_summary.csv',index=False)
    category.groupby(['model','metric','query_position','query_token','category'],as_index=False)[['mass','per_token_mean','visible_tokens']].mean().to_csv(out/'category_summary.csv',index=False)
    per_position=positions.groupby(['model','metric','query_position','query_token','source_position','source_token','causally_visible'],as_index=False).mass.mean()
    per_position.to_csv(out/'per_source_token_summary.csv',index=False)
    for metric in ['attention','message_norm']:
        # One readable source-composition summary across models and target queries.
        fig,axes=plt.subplots(1,3,figsize=(19,5.5),sharex=True)
        for axis,name in zip(axes,MODELS):
            bottom=np.zeros(5)
            for group,label,color in GROUPS:
                d=data[data.model.eq(name)&data.metric.eq(metric)&data.source_group.eq(group)].groupby('query_token').mass.mean()
                vals=np.array([d.get(t,0) for t in TARGETS])*100
                axis.barh(range(5),vals,left=bottom,color=color,label=label)
                for yi,(left,val) in enumerate(zip(bottom,vals)):
                    if val>=8: axis.text(left+val/2,yi,f'{val:.1f}%',ha='center',va='center',color='white',fontsize=8)
                bottom+=vals
            axis.set(yticks=range(5),yticklabels=TARGET_LABELS,
                     xlabel='Source-group mass (%)',title=name,xlim=(0,100))
            axis.invert_yaxis(); axis.legend(fontsize=7,ncols=2,loc='upper center',bbox_to_anchor=(.5,-.12))
        finish(fig,out/f'{metric}_source_summary.png',[
            'Y names the exact query position; X is the source-group percentage averaged equally over model layers. Each horizontal bar sums to 100%.',
            *notes()[2:]],title=f'{metric}: where do {PROFILE_TITLE} queries receive attention messages?')
        # Separate every target query, retaining each actual layer.
        for token in TARGETS:
            fig,axes=plt.subplots(1,3,figsize=(18,4.5),sharey=True)
            for axis,name in zip(axes,MODELS):
                sub=data[data.model.eq(name)&data.metric.eq(metric)&data.query_token.eq(token)]
                for group,label,color in GROUPS:
                    d=sub[sub.source_group.eq(group)]
                    axis.plot(d.layer,d.mass*100,'.-',color=color,label=label)
                axis.set(title=name,xlabel='Attention layer index (0 = first)',ylabel='Source-group mass (%)',ylim=(0,100))
                axis.legend(fontsize=6.7,ncols=2); axis.grid(alpha=.2)
            finish(fig,out/'queries'/token/f'{metric}_source_groups_by_layer.png',notes(),
                   title=f'{metric} | query {token} | self versus every other source group')
            for mode,field in [('category_mass','mass'),('category_per_token','per_token_mean')]:
                fig,axes=plt.subplots(1,3,figsize=(18,4.5),sharey=True)
                for axis,name in zip(axes,MODELS):
                    sub=category[category.model.eq(name)&category.metric.eq(metric)&category.query_token.eq(token)]
                    for key,label in CATS:
                        d=sub[sub.category.eq(key)]
                        axis.plot(d.layer,d[field]*100,'.-',label=label)
                    axis.set(title=name,xlabel='Attention layer index (0 = first)',ylabel='Category mass (%)' if field=='mass' else 'Mean mass per visible source token (%)')
                    axis.set_ylim(bottom=0); axis.legend(fontsize=7,ncols=2); axis.grid(alpha=.2)
                finish(fig,out/'queries'/token/f'{metric}_{mode}_by_layer.png',notes(),title=f'{metric} | query {token} | {mode.replace("_"," ")}')
        # Pooled source categories: option labels versus Answer versus all five queries.
        for mode,field in [('category_mass','mass'),('category_per_token','per_token_mean')]:
            fig,axes=plt.subplots(3,3,figsize=(18,12),sharey=True)
            pools=([('Question the query',TARGETS[:1]),('Answer-choice the queries',TARGETS[1:]),('All five the queries',TARGETS)]
                   if QUERY_SET=='the' else [('Choice-label queries',TARGETS[:4]),('Answer-marker query',TARGETS[4:]),('All five other-format queries',TARGETS)])
            for row,(group,selected) in enumerate(pools):
                for col,name in enumerate(MODELS):
                    axis=axes[row,col]
                    sub=category[category.model.eq(name)&category.metric.eq(metric)&category.query_token.isin(selected)]
                    for key,label in CATS:
                        d=sub[sub.category.eq(key)].groupby('layer',as_index=False)[field].mean()
                        axis.plot(d.layer,d[field]*100,'.-',label=label)
                    axis.set(title=f'{name} | {group}',xlabel='Attention layer index (0 = first)',ylabel='Category mass (%)' if field=='mass' else 'Mean mass per visible source token (%)')
                    axis.set_ylim(bottom=0); axis.legend(fontsize=6.5,ncols=2); axis.grid(alpha=.2)
            finish(fig,out/f'{metric}_{mode}_by_layer.png',notes(),title=f'{metric}: source categories for {PROFILE_TITLE} queries')
    # Individual attention rows: source-token X, layer-colored curves.
    for token in TARGETS:
        fig,axes=plt.subplots(1,3,figsize=(19,4.5),sharey=True)
        for axis,name in zip(axes,MODELS):
            df=positions[positions.model.eq(name)&positions.metric.eq('attention')&positions.query_token.eq(token)&positions.causally_visible]
            layers=sorted(set(np.linspace(df.layer.min(),df.layer.max(),5,dtype=int)))
            for li in layers:
                d=df[df.layer.eq(li)].sort_values('source_position')
                axis.plot(d.source_position,d.mass*100,'.-',label=f'Layer {li}')
            labels=df.drop_duplicates('source_position').sort_values('source_position')
            axis.set_xticks(labels.source_position,[f'p{k}: {t}' for k,t in zip(labels.source_position,labels.source_token)],rotation=75,ha='right',fontsize=6.5)
            axis.set(title=name,xlabel='Visible source position and exact decoded token',ylabel='Mean attention probability (%)')
            axis.legend(fontsize=7,ncols=2); axis.grid(alpha=.2)
        finish(fig,out/'queries'/token/'attention_row.png',[
            f'Query is {token}. X enumerates causally visible source positions. Y is head-mean attention probability; five representative layers are shown in the legend.',
            'Every layer and individual head remains available in the referenced original central NPZ, and all layer/source-position means are in CSV.',
            *notes()[4:]],title=f'Actual attention row for query {token}: individual source tokens')
    write_report(out,data,per_position)


def write_report(out,data,positions):
    if QUERY_SET=='the':
        return write_the_report(out,data)
    rows=['# Attention sources of formatting tokens other than newline and colon','',
          'This is a preliminary experiment extending the cached attention analysis of the same fixed ARC prompt in Qwen3-4B/8B/14B. The five additional queries are p10 A, p17 B, p23 C, p29 D and p35 Answer. Newline-containing tokens and colons are excluded from this query set.','',
          '![Attention source summary](attention_source_summary.png)','',
          '![Output-message magnitude control](message_norm_source_summary.png)','',
          '![Per-token source-category averages, every layer](attention_category_per_token_by_layer.png)','',
          '## Protocol and interpretation','',
          'Reuse complete saved attention probabilities A and value projections V. No new model forward/backward pass, training, or generation is run. GPU1 only multiplies cached A/V messages by W_o weights read from the exact original checkpoint revision. A saved newline query is reproduced in each layer as a numerical control. The ongoing NLG job is not stopped.','',
          r'$a_{\ell qk}=H^{-1}\sum_h\widetilde A_{\ell hqk}$, where each original attention row is normalized in FP32. $M(G)=\sum_{k\in G,k\le q}a_{\ell qk}$; per-token mean is $M(G)/|G\cap\{0,\ldots,q\}|$. Empty categories have missing per-token means.','',
          r'The output-message control normalizes $\|W_o\operatorname{concat}_h(A_{hqk}V_{hk})\|_2$ across source positions. It is a message-magnitude share, not explained energy: source vectors can cancel. Bias is excluded.','',
          'Six disjoint source groups are self, newline, colon, other formatting positions, first input position p0 Which, and remaining lexical positions. A source cannot be counted twice. The first position is separated explicitly so a large fixed-position weight is not silently described as broad semantic content.','',
          'Grammatical/TF-IDF source categories intentionally overlap and are not a partition. Uniform visible BPE-position means are used; previous TF-IDF membership is retained without TF-IDF score weighting. Different queries have different visible prefix lengths and are not position-matched controls.','',
          '## Mean source shares across layers','',
          '| Model | Query | Self attention | First-position attention | Other positions combined | Self message norm share |',
          '|---|---|---:|---:|---:|---:|']
    avg=data.groupby(['model','metric','query_token','source_group']).mass.mean()
    for name in MODELS:
        for token in ['A','B','C','D','Answer']:
            own=avg.get((name,'attention',token,'self'),0)
            first=avg.get((name,'attention',token,'first_position'),0)
            norm=avg.get((name,'message_norm',token,'self'),0)
            rows.append(f'| {name} | {token} | {own:.2%} | {first:.2%} | {1-own:.2%} | {norm:.2%} |')
    attn_first=data[data.metric.eq('attention')&data.source_group.eq('first_position')].groupby(['model','query_token']).mass.mean()
    message_first=data[data.metric.eq('message_norm')&data.source_group.eq('first_position')].groupby(['model','query_token']).mass.mean()
    rows += ['', '## Observations for this fixed prompt','',
             f'- Across the fifteen query/model combinations, the first input position Which receives {attn_first.min():.1%}–{attn_first.max():.1%} of raw attention on average across layers. However, its output-message norm share is only {message_first.min():.1%}–{message_first.max():.1%}. A large attention probability does not imply the same share of transmitted message magnitude.',
             '- Contributions are distributed among the self position, previous formatting positions, and lexical positions. The output-message norm control changes their relative proportions substantially; inspect it alongside raw attention.',
             '- Which at position zero is itself contextualized differently at each layer. Neither its probability nor its norm share establishes that the human meaning of Which is the ultimate source of the formatting query representation.', '',
             '## Individual query figures','',
             '| Query | Source groups across all layers | Per-source-token category averages | Actual attention row |',
             '|---|---|---|---|']
    for token in ['A','B','C','D','Answer']:
        rows.append(f'| {token} | [curve](queries/{token}/attention_source_groups_by_layer.png) | [curve](queries/{token}/attention_category_per_token_by_layer.png) | [row](queries/{token}/attention_row.png) |')
    rows += ['', '## Data and limits','',
             '[Source summary](source_summary.csv), [category summary](category_summary.csv), [every source-token mean](per_source_token_summary.csv). Each model directory contains per-layer/per-query source-group, category and source-position CSVs, exact token memberships, checkpoint revision, and reproduction checks. Derived norm arrays use central ignored NPZ storage; the original complete attention array is referenced rather than duplicated.','',
             'Attention is direct one-layer routing over contextualized value vectors. A source position can already contain information from earlier tokens. Neither probability nor norm share determines ultimate semantic origin, mutual information, counterfactual token effects, or pruning safety. The first-position result alone does not establish the causal role of the word Which. Only one fixed prompt is measured.']
    (out/'report.md').write_text('\n'.join(rows)+'\n')


def write_the_report(out,data):
    rows=['# Attention sources of five the-token query positions','',
          'This preliminary experiment uses the same fixed 37-token ARC prompt and the same Qwen3-4B/8B/14B checkpoints. The exact token ID is 279, decoded as a leading space followed by the. The five occurrences are p4 in the question and p12/p19/p25/p31 in options A/B/C/D. They have identical static embeddings but different contextual representations and causal prefixes.','',
          '![Attention source summary](attention_source_summary.png)','',
          '![Output-message magnitude control](message_norm_source_summary.png)','',
          '![Category average per visible source token](attention_category_per_token_by_layer.png)','',
          '## Measurement','',*['- '+note for note in notes()], '',
          r'$a_{\ell qk}=H^{-1}\sum_h\widetilde A_{\ell hqk}$; group mass is $M(G)=\sum_{k\in G,k\le q}a_{\ell qk}$. Per-token means divide by the number of visible selected BPE positions. Empty categories are missing, not zero.','',
          r'The message control uses $\|W_o\operatorname{concat}_h(A_{hqk}V_{hk})\|_2$, normalized across source positions. It omits bias and does not account for vector cancellation as additive energy.','',
          '## Mean source shares across layers','',
          '| Model | Query | Self attention | Other the attention | First-position attention | Self message norm share |',
          '|---|---|---:|---:|---:|---:|']
    avg=data.groupby(['model','metric','query_token','source_group']).mass.mean()
    for name in MODELS:
        for token,label in zip(TARGETS,TARGET_LABELS):
            a=avg.get((name,'attention',token,'self'),0)
            b=avg.get((name,'attention',token,'other_the'),0)
            c=avg.get((name,'attention',token,'first_position'),0)
            d=avg.get((name,'message_norm',token,'self'),0)
            rows.append(f'| {name} | {label} | {a:.2%} | {b:.2%} | {c:.2%} | {d:.2%} |')
    rows += ['', '## Each query, every layer','',
             '| Query | Attention source curves | Output-message source curves | Per-source-token category means | Actual attention row |',
             '|---|---|---|---|---|']
    for token,label in zip(TARGETS,TARGET_LABELS):
        rows.append(f'| {label} | [curve](queries/{token}/attention_source_groups_by_layer.png) | [curve](queries/{token}/message_norm_source_groups_by_layer.png) | [curve](queries/{token}/attention_category_per_token_by_layer.png) | [row](queries/{token}/attention_row.png) |')
    rows += ['', '## Raw data and checks','',
             '[Source summary](source_summary.csv), [category summary](category_summary.csv), [every source-token mean](per_source_token_summary.csv). Per-model CSVs retain all query/layer/source and category values, counts, exact memberships and checkpoints. Central ignored NPZ holds derived arrays; original A/V arrays are referenced. A saved newline query is reconstructed using the same cached A/V and checkpoint W_o as a numerical reproduction control.','',
             'Category averages show question-only the, the four choice occurrences, and all five occurrences separately. First-position attention does not establish the semantic importance of Which. Direct source positions can contain information accumulated through earlier layers, so these diagnostics are not ultimate causal information fractions. Only one fixed prompt is tested; no pruning conclusion follows. Existing NLG jobs are not stopped.']
    (out/'report.md').write_text('\n'.join(rows)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--query_set',choices=['other_format','the'],default='other_format')
    parser.add_argument('--plot_only',action='store_true',help='Replot saved derived CSVs without GPU work.')
    args=parser.parse_args(); configure_query_set(args.query_set)
    if args.out is None:
        suffix='the_token_attention_v1' if QUERY_SET=='the' else 'other_format_token_attention_v1'
        args.out=ROOT/'preliminary/results'/(datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S_')+suffix)
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(8)
    if args.plot_only:
        draw(args.out)
        return
    for name in MODELS:
        save(args.out/'status.json',dict(state='running',model=name))
        run_model(name,args.out)
    draw(args.out)
    save(args.out/'status.json',dict(state='complete',models=MODELS,queries_per_model=5))
    (args.out/'report_complete').touch()


if __name__=='__main__':
    main()

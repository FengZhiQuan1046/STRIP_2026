#!/usr/bin/env python3
"""Verb-only token embedding energy under the existing sigma-neutral DEU rank."""
import argparse,csv,gc,json,re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import input_token_direct_projection as base

SOURCE=base.ROOT/'preliminary/results/20261209_150633_input_token_projection_v1'
RANKS=base.ROOT/'preliminary/results/20261209_202934_input_token_projection_sigma_neutral_v1'
OUT=base.ROOT/'preliminary/results/20261210_001123_input_token_projection_verbs_v1'
QUESTION='Which body system protects the brain from getting bumped?'
VERBS={'protects':'VBZ','getting':'VBG','bumped':'VBN'}


def csv_save(path,rows):
    if not rows: return
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def select_verbs(doc):
    # Fixed-input linguistic annotation is made before inspecting projection scores.
    question=doc['text'].splitlines()[0]
    assert question==QUESTION, 'A different question requires a new independently reviewed verb annotation'
    words=[]; weights=np.zeros(len(doc['input_ids']),np.float64)
    for match in re.finditer(r'[A-Za-z]+',question):
        if match.group() not in VERBS: continue
        start,end=match.span()
        overlap=np.array([max(0,min(end,b)-max(start,a)) for a,b in doc['offsets']],float)
        assert overlap.sum()==len(match.group())
        w=overlap/overlap.sum(); weights+=w/len(VERBS)
        positions=np.flatnonzero(w)
        words.append(dict(word=match.group(),penn_pos=VERBS[match.group()],character_span=[start,end],
            token_positions=positions.tolist(),token_ids=[doc['input_ids'][i] for i in positions],
            token_strings=[doc['token_strings'][i] for i in positions],piece_weights=w[positions].tolist()))
    assert len(words)==3 and np.isclose(weights.sum(),1)
    return dict(annotation_method='Manual Penn Treebank-style annotation of the fixed question, determined linguistically before examining projections; not automatic POS tagger output',
        scope='Question sentence only; choice labels and Answer: are prompt formatting, not sentence verbs',
        question=question,verbs=words,position_weights=weights.tolist(),
        auxiliary_policy='Include verbal auxiliaries and participles: getting (VBG) and bumped (VBN) are both included in the get-passive construction')


@torch.inference_mode()
def run(model,device,limit=None):
    out=OUT/model; out.mkdir(parents=True,exist_ok=True)
    data=base.read(RANKS/model/'inputs.json'); doc=data['documents'][data['fixed_index']]
    selected=select_verbs(doc); base.save(out/'verb_selection.json',dict(case_id=doc['id'],task=doc['task'],full_prompt=doc['text'],**selected))
    paths=sorted((RANKS/model).glob('layer_*_proj/input_embedding/native_gradient_all_positions_sigma_neutral/fixed_input_bins.csv'))
    if limit: paths=paths[:limit]
    curves=[]; summaries=[]
    for path in paths:
        module_name=path.parents[2].name; layer=int(module_name.split('_')[1]); site='_'.join(module_name.split('_')[2:])
        target=out/module_name; target.mkdir(exist_ok=True)
        raw_path=base.npz_path(SOURCE/model/module_name/'input_embedding/raw_direct_projection.npz')
        with np.load(raw_path) as z:
            ids=z['token_ids']; index={int(t):i for i,t in enumerate(ids)}
            positions=sorted(set(p for word in selected['verbs'] for p in word['token_positions']))
            indices=[index[doc['input_ids'][p]] for p in positions]
            # Read existing coefficients; no new embedding projection, clustering, or model inference.
            raw=z['raw_projections'][indices]; norms=z['token_norms'][indices]
        pos_index={p:i for i,p in enumerate(positions)}
        unit=torch.tensor(raw/norms[:,None],device=device); per_piece=unit.square()
        word_weights=np.zeros((3,len(positions)),np.float32)
        for j,word in enumerate(selected['verbs']):
            for p,w in zip(word['token_positions'],word['piece_weights']): word_weights[j,pos_index[p]]=w
        word_energy=(torch.tensor(word_weights,device=device)@per_piece).cpu().numpy()
        verb_energy=word_energy.mean(0)
        error=float(abs(word_energy.sum(1)-1).max()); assert error<1e-3, error
        with np.load(base.npz_path(path.parents[1]/'ranking_scores.npz')) as z:
            order=z['native_gradient_all_positions_sigma_neutral_order']; score=z['native_gradient_all_positions_sigma_neutral_score']
        assert len(order)==len(verb_energy)
        vb=base.bin_sum(verb_energy,order); wb=base.bin_sum(word_energy,order)
        baseline=pd.read_csv(path); rows=[]
        for j,row in enumerate(baseline.to_dict('records')):
            row.update(model=model,layer=layer,module=site,verb_energy=float(vb[j]),verb_enrichment=float(vb[j]/row['vocabulary_energy']))
            for k,word in enumerate(selected['verbs']): row[word['word']+'_energy']=float(wb[k,j])
            rows.append(row)
        csv_save(target/'fixed_input_verb_bins.csv',rows); curves+=rows
        base.np.savez_compressed(base.npz_path(target/'verb_direction_energy.npz'),word_energy=word_energy,verb_energy=verb_energy,
            words=np.array([w['word'] for w in selected['verbs']]),token_positions=np.array(positions),word_piece_weights=word_weights,rank_order=order,ranking_score=score)
        summary=dict(model=model,layer=layer,module=site,verb_front5_energy=float(vb[0]),verb_tail5_energy=float(vb[-1]),
            verb_head10_energy=float(verb_energy[order[:len(order)//10]].sum()),unit_energy_sum_max_error=error)
        summaries.append(summary); base.save(target/'provenance.json',dict(raw_projection=str(raw_path.relative_to(base.ROOT)),ranking=str(base.npz_path(path.parents[1]/'ranking_scores.npz').relative_to(base.ROOT)),**summary))
        base.save(OUT/'status.json',dict(state='running',model=model,layer=layer,module=site,completed_modules_this_model=len(summaries)))
        print(model,module_name,'verb projection complete',flush=True)
        del unit,per_piece; gc.collect()
    csv_save(out/'all_layer_curves.csv',curves); csv_save(out/'layer_summary.csv',summaries)
    base.save(out/'status.json',dict(state='complete',modules=len(summaries),verbs=[w['word'] for w in selected['verbs']]))
    plot_and_report()


def plot_and_report():
    files=[OUT/m/'all_layer_curves.csv' for m in base.MODELS if (OUT/m/'all_layer_curves.csv').exists()]
    if not files: return
    df=pd.concat([pd.read_csv(p) for p in files],ignore_index=True)
    fig,axes=base.plt.subplots(2,3,figsize=(18,9),sharex=True,sharey=True)
    word_fig,word_axes=base.plt.subplots(2,3,figsize=(18,9),sharex=True,sharey=True)
    averages=[]; summary=[]
    for col,model in enumerate(base.MODELS):
        for r,site in enumerate(['up_proj','down_proj']):
            data=df[df.model.eq(model)&df.module.eq(site)]; a=axes[r,col]; w=word_axes[r,col]
            if data.empty:
                for ax in [a,w]: ax.set_title(f'{model} | {site} | pending')
                continue
            avg=data.groupby('rank_percentile').mean(numeric_only=True); n=data.layer.nunique(); x=avg.index.values
            for key,label,color,style in [('all_energy','All input positions','tab:blue','-'),('unique_energy','Unique input token IDs','tab:purple','-'),
                    ('key_energy','TF-IDF keyword pieces','tab:orange','-'),('verb_energy','Verbs: protects + getting + bumped','tab:green','-'),('vocabulary_energy','Whole vocabulary','black','--')]:
                a.plot(x,avg[key],color=color,ls=style,marker='.' if style=='-' else None,label=label)
            for word,color in [('protects','tab:green'),('getting','tab:red'),('bumped','tab:cyan')]:
                w.plot(x,avg[word+'_energy'],color=color,marker='.',label=word)
            w.plot(x,avg.vocabulary_energy,'k--',label='Whole vocabulary')
            for ax in [a,w]:
                ax.axhline(.05,color='gray',ls=':',label='Equal-energy reference: 0.05'); ax.legend(fontsize=7)
                ax.set(title=f'{model} | {site} | mean of {n} layers',xlabel='Sigma-neutral gradient score-rank percentile (0 = highest)',ylabel='Energy share in each 5%-of-directions bin',xlim=(0,100))
            for percentile,row in avg.iterrows(): averages.append(dict(model=model,module=site,rank_percentile=float(percentile),**{k:float(row[k]) for k in ['all_energy','unique_energy','key_energy','verb_energy','vocabulary_energy','verb_enrichment','protects_energy','getting_energy','bumped_energy']}))
            summary.append(dict(model=model,module=site,layers=int(n),verb_front5_energy=float(avg.verb_energy.iloc[0]),verb_tail5_energy=float(avg.verb_energy.iloc[-1]),
                verb_front5_enrichment=float(avg.verb_enrichment.iloc[0]),minimum_mean_verb_bin_energy=float(avg.verb_energy.min()),maximum_mean_verb_bin_energy=float(avg.verb_energy.max())))
    fig.suptitle('Verb-token energy under sigma-neutral DEU ranking: comparison with all input tokens',fontsize=14)
    base.add_reading_guide(fig,[
        'Same fixed input: Which body system protects the brain from getting bumped? Columns = three models; top = Up detector directions; bottom = Down effector directions.',
        'Green averages the manually POS-annotated verbs protects (VBZ), getting (VBG), bumped (VBN). Include auxiliaries/participles; each verb occurrence has equal total weight.',
        'Blue = all input positions including repetition; purple = unique input token IDs; orange = the unchanged TF-IDF keywords; black dashed = whole vocabulary.',
        'X sorts absolute native first-order contribution divided by sigma, highest first. Y sums squared unit-token projections in each 5% direction bin; no sigma multiplier.',
        'Each curve averages completed layers equally. Twenty bins sum to approximately one for each curve. Gray dotted 0.05 = equal energy across twenty bins.',
        'BPE pieces of a verb share its weight by character overlap. Question verbs are selected from text before inspecting scores; prompt labels such as Answer: are excluded.',
        'All six panels share one Y scale. These are static embedding projections for one input, not contextual verb representations or evidence that late DEUs are safe to prune.'
    ])
    fig.savefig(OUT/'sigma_neutral_verb_token_overview.png',dpi=160); base.plt.close(fig)
    word_fig.suptitle('Individual verb-token energy under the same sigma-neutral DEU ranking',fontsize=14)
    base.add_reading_guide(word_fig,[
        'Each colored line represents one verb in the fixed question: protects, getting, or bumped. Black dashed = whole vocabulary; gray dotted = equal energy reference 0.05.',
        'X = descending |native first-order contribution| / sigma rank percentile. Y = squared unit-token projection energy summed in each 5% direction bin.',
        'Each verb is averaged over all its BPE pieces by character-overlap weights, then over layers equally. Twenty bins sum to about one for every individual verb.',
        'Top = Up; bottom = Down; columns = three models. All panels share a Y scale. Getting is included as a verbal auxiliary in the get-passive construction.',
        'Token vectors and ranks are reused from the completed fixed-input experiment. These curves do not identify a contextual verb circuit or measure causal necessity.'
    ])
    word_fig.savefig(OUT/'individual_verbs_overview.png',dpi=160); base.plt.close(word_fig)
    csv_save(OUT/'mean_rank_curves.csv',averages); csv_save(OUT/'cross_layer_summary.csv',summary)
    lines=['# Verb-token projection energy','',
        '![Verb energy versus other token subsets](sigma_neutral_verb_token_overview.png)','',
        '![Individual verb curves](individual_verbs_overview.png)','',
        '## Fixed linguistic selection','',
        'Question: **Which body system protects the brain from getting bumped?**','',
        'Verbs: **protects (VBZ), getting (VBG), bumped (VBN)**. These are manually reviewed Penn Treebank-style tags for this exact question, not automatic tagger predictions. Getting is counted as a verbal auxiliary in a get-passive construction; bumped is the passive participle. Choice labels and the Answer: prompt marker are not question verbs. The annotation is fixed independently of projection scores.','',
        '## Measurement','',
        r'$$E_i^{\mathrm{verbs}}=\frac{1}{3}\sum_{w\in\{\mathrm{protects,getting,bumped}\}}\sum_{t\in\mathrm{BPE}(w)}\alpha_{w,t}(\hat e_t^Tq_i)^2,\qquad\sum_t\alpha_{w,t}=1.$$','',
        'Every verb occurrence has equal total weight; overlapping BPE pieces share that weight in proportion to character overlap. In this input every selected verb is exactly one saved BPE token. All directions form the existing orthonormal basis, so each verb energy vector sums to about one. Each plotted point sums 5% of directions and each model/module curve averages layers equally.','',
        'Ranking, fixed input, token vectors and comparison curves are reused from the completed sigma-neutral experiment. Input embedding vectors are primary for Up and Down. No new inference, training or clustering occurs. The same GPU1 tmux execution policy is used. Raw arrays are saved through central ignored NPZ storage; CSV, JSON, reports and figures remain visible.','',
        '## Completed broad summaries','',
        '| Model | Module | Layers | Verb energy: first 5% | Verb energy: last 5% | First-bin verb / vocabulary enrichment |','|---|---|---:|---:|---:|---:|']
    for row in summary:
        lines.append(f"| {row['model']} | {row['module']} | {row['layers']} | {100*row['verb_front5_energy']:.2f}% | {100*row['verb_tail5_energy']:.2f}% | {row['verb_front5_enrichment']:.3f} |")
    lines+=['','These values describe this one fixed sentence. A leading peak, if present, shows geometric alignment with verb-token embeddings; it does not establish contextual grammar processing, a verb circuit or pruning safety. Layer averaging can conceal exceptions. Compare the individual verb curves before interpreting an average.','',
        '[Cross-layer summaries](cross_layer_summary.csv), [mean rank curves](mean_rank_curves.csv). Each model directory contains exact input text, annotated verb spans/token positions/weights, per-layer bin data and provenance.','']
    (OUT/'report.md').write_text('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=OUT); p.add_argument('--model',choices=base.MODELS); p.add_argument('--limit-modules',type=int); a=p.parse_args()
    OUT=a.out; OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(8)
    for model in ([a.model] if a.model else base.MODELS): run(model,torch.device('cuda'),a.limit_modules)
    base.save(OUT/'status.json',dict(state='complete')); (OUT/'report_complete').touch()

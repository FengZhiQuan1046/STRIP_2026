#!/usr/bin/env python3
"""Exact token decomposition of the fixed-input leading-rank projection peak."""
import argparse,csv,gc
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import input_token_direct_projection as base

SOURCE=base.ROOT/'preliminary/results/20261209_150633_input_token_projection_v1'
RANKS=base.ROOT/'preliminary/results/20261209_202934_input_token_projection_sigma_neutral_v1'
OUT=base.ROOT/'preliminary/results/20261210_003911_input_token_peak_attribution_v1'


def write_csv(path,rows):
    if not rows: return
    with path.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def label(s):
    return s.replace('\n','[NL]').replace('\t','[TAB]').replace(' ','[SP]')


def input_metadata(model):
    d=base.read(RANKS/model/'inputs.json'); doc=d['documents'][d['fixed_index']]
    positions=[i for i,v in enumerate(doc['valid_positions']) if v]
    counts=Counter(doc['input_ids'][i] for i in positions)
    ids=np.array(sorted(counts)); texts={t:doc['token_strings'][doc['input_ids'].index(t)] for t in ids}
    return doc,positions,ids,np.array([counts[t] for t in ids]),texts


@torch.inference_mode()
def run(model,device,limit=None):
    out=OUT/model; out.mkdir(parents=True,exist_ok=True)
    doc,positions,ids,counts,texts=input_metadata(model); n=len(positions)
    base.save(out/'input_tokens.json',dict(case_id=doc['id'],task=doc['task'],full_prompt=doc['text'],valid_position_count=n,
        positions=[dict(position=p,token_id=doc['input_ids'][p],text=doc['token_strings'][p],label=label(doc['token_strings'][p])) for p in positions],
        token_types=[dict(token_id=int(t),text=texts[t],label=label(texts[t]),count=int(c)) for t,c in zip(ids,counts)]))
    paths=sorted((RANKS/model).glob('layer_*_proj/input_embedding/native_gradient_all_positions_sigma_neutral/fixed_input_bins.csv'))
    if limit: paths=paths[:limit]
    head_rows=[]; curve_rows=[]; module_rows=[]
    for path in paths:
        mod=path.parents[2].name; layer=int(mod.split('_')[1]); site='_'.join(mod.split('_')[2:])
        target=out/mod; target.mkdir(exist_ok=True)
        stored=base.npz_path(target/'token_bin_energy.npz')
        if stored.exists():
            with np.load(stored) as z:
                energy=z['token_bin_energy']; vocab=z['vocabulary_bin_energy']; order=z['rank_order']; mass=z['bin_direction_fraction']; error=float(z['energy_sum_error']); reconstruction_error=float(z['reconstruction_error'])
        else:
            raw_path=base.npz_path(SOURCE/model/mod/'input_embedding/raw_direct_projection.npz')
            with np.load(raw_path) as z:
                index={int(t):i for i,t in enumerate(z['token_ids'])}; rows=[index[t] for t in ids]
                raw=z['raw_projections'][rows]; norms=z['token_norms'][rows]; vocabulary=z['vocabulary_unit']
            with np.load(base.npz_path(path.parents[1]/'ranking_scores.npz')) as z: order=z['native_gradient_all_positions_sigma_neutral_order']
            unit=torch.tensor(raw/norms[:,None],device=device); square=unit.square(); groups=np.array_split(order,20)
            energy=torch.stack([square[:,torch.tensor(group,device=device)].sum(1) for group in groups],1).cpu().numpy()
            vocab=base.bin_sum(vocabulary,order); mass=np.array([len(group)/len(order) for group in groups]); error=float(abs(energy.sum(1)-1).max())
            baseline=pd.read_csv(path); all_curve=counts@energy/n
            reconstruction_error=float(abs(all_curve-baseline.all_energy.values).max())
            assert error<1e-3 and reconstruction_error<1e-6,(error,reconstruction_error)
            np.savez_compressed(stored,token_bin_energy=energy,token_ids=ids,counts=counts,vocabulary_bin_energy=vocab,
                rank_order=order,bin_direction_fraction=mass,energy_sum_error=error,reconstruction_error=reconstruction_error)
            del unit,square; gc.collect()
        weight=counts/n; contribution=weight[:,None]*energy; excess=weight[:,None]*(energy-vocab[None,:]); uniform_excess=weight[:,None]*(energy-mass[None,:])
        assert np.allclose(contribution.sum(0),counts@energy/n,atol=1e-8)
        assert np.allclose(excess.sum(0),contribution.sum(0)-vocab,atol=1e-8)
        rows=[]
        for i,t in enumerate(ids):
            for b in range(20):
                rows.append(dict(model=model,layer=layer,module=site,token_id=int(t),token=texts[t],display_token=label(texts[t]),count=int(counts[i]),
                    rank_percentile=(b+.5)*5,token_energy=float(energy[i,b]),frequency_weight=float(weight[i]),
                    contribution=float(contribution[i,b]),vocabulary_energy=float(vocab[b]),vocabulary_excess=float(excess[i,b]),uniform_excess=float(uniform_excess[i,b])))
            head_rows.append(dict(model=model,layer=layer,module=site,token_id=int(t),token=texts[t],display_token=label(texts[t]),count=int(counts[i]),
                own_head5_energy=float(energy[i,0]),raw_head5_contribution=float(contribution[i,0]),head5_energy_share=float(contribution[i,0]/contribution[:,0].sum()),
                vocabulary_excess=float(excess[i,0]),uniform_excess=float(uniform_excess[i,0])))
        write_csv(target/'token_rank_contributions.csv',rows); curve_rows+=rows
        module_rows.append(dict(model=model,layer=layer,module=site,all_head5_energy=float(contribution[:,0].sum()),vocabulary_head5_energy=float(vocab[0]),
            net_head5_excess=float(excess[:,0].sum()),unit_energy_sum_max_error=error,reconstruction_max_error=reconstruction_error))
        base.save(target/'provenance.json',dict(source_raw_npz=str(base.npz_path(SOURCE/model/mod/'input_embedding/raw_direct_projection.npz').relative_to(base.ROOT)),
            source_rank_npz=str(base.npz_path(path.parents[1]/'ranking_scores.npz').relative_to(base.ROOT)),scope='Exact static embedding-energy decomposition; original input, weights and DEU ranking remain fixed',
            input_positions=n,unique_token_ids=len(ids),reconstruction_max_error=reconstruction_error))
        base.save(OUT/'status.json',dict(state='running',model=model,module=mod,completed_modules_this_model=len(module_rows)))
        print(model,mod,'token attribution complete',flush=True)
    write_csv(out/'all_head_token_contributions.csv',head_rows); write_csv(out/'all_rank_token_contributions.csv',curve_rows); write_csv(out/'module_summary.csv',module_rows)
    base.save(out/'status.json',dict(state='complete',modules=len(module_rows))); plot_and_report()


def plot_and_report():
    files=[OUT/m/'all_rank_token_contributions.csv' for m in base.MODELS if (OUT/m/'all_rank_token_contributions.csv').exists()]
    if not files: return
    df=pd.concat([pd.read_csv(p,keep_default_na=False) for p in files],ignore_index=True)
    fig,axes=base.plt.subplots(2,3,figsize=(18,10))
    raw_fig,raw_axes=base.plt.subplots(2,3,figsize=(18,10))
    removal_fig,removal_axes=base.plt.subplots(2,3,figsize=(18,9),sharex=True,sharey=True)
    heat_fig,heat_axes=base.plt.subplots(2,3,figsize=(20,15),sharex=True)
    summaries=[]; mean_rows=[]; heat_items=[]; top_records=[]
    for col,model in enumerate(base.MODELS):
        for row,site in enumerate(['up_proj','down_proj']):
            data=df[df.model.eq(model)&df.module.eq(site)]
            a=axes[row,col]; ra=raw_axes[row,col]; rem=removal_axes[row,col]; ha=heat_axes[row,col]
            if data.empty:
                for ax in [a,ra,rem,ha]: ax.set_title(f'{model} | {site} | pending')
                continue
            avg=data.groupby(['token_id','rank_percentile'],as_index=False).agg(token=('token','first'),display_token=('display_token','first'),count=('count','first'),token_energy=('token_energy','mean'),
                contribution=('contribution','mean'),vocabulary_energy=('vocabulary_energy','mean'),vocabulary_excess=('vocabulary_excess','mean'),uniform_excess=('uniform_excess','mean'))
            avg.insert(0,'module',site); avg.insert(0,'model',model); mean_rows+=avg.to_dict('records')
            front=avg[avg.rank_percentile.eq(2.5)].copy(); n=int(front['count'].sum()); nl=data.layer.nunique()
            front['energy_share']=front.contribution/front.contribution.sum()
            front['positive_excess_share']=front.vocabulary_excess.clip(lower=0)/front.vocabulary_excess.clip(lower=0).sum()
            peak=front.sort_values('vocabulary_excess',ascending=False); raw=front.sort_values('contribution',ascending=False)
            for mode,table,ax,metric,title in [('excess',peak,a,'vocabulary_excess','Excess above whole-vocabulary reference'),('raw',raw,ra,'contribution','Total leading-bin energy contribution')]:
                chosen=table.head(8).copy()
                remainder=float(table[metric].sum()-chosen[metric].sum())
                values=np.r_[chosen[metric].values,remainder]*100
                labels=[f"{t} (x{int(c)})" for t,c in zip(chosen.display_token,chosen['count'])]+['All remaining token IDs']
                colors=['tab:red' if x>=0 else 'tab:blue' for x in values]; colors[-1]='gray'
                ax.barh(np.arange(len(values)),values,color=colors); ax.set_yticks(np.arange(len(values)),labels,fontsize=8); ax.invert_yaxis(); ax.axvline(0,color='black',lw=.7)
                ax.set(title=f'{model} | {site} | {nl} layers',xlabel='Contribution to input energy (percentage points)')
                for i,value in enumerate(values): ax.annotate(f'{value:+.3f}' if mode=='excess' else f'{value:.3f}',(value,i),xytext=(3 if value>=0 else -3,0),textcoords='offset points',ha='left' if value>=0 else 'right',va='center',fontsize=7)
                ax.margins(x=.22)
            top2=peak.head(3).token_id.tolist()
            positions=base.read(OUT/model/'input_tokens.json')['positions']
            allcurve=avg.groupby('rank_percentile').contribution.sum(); vocab=avg.groupby('rank_percentile').vocabulary_energy.first(); x=allcurve.index.values
            rem.plot(x,allcurve.values,marker='.',label='All input positions',color='tab:blue')
            removal=[]
            for k,color in [(1,'tab:purple'),(2,'tab:green'),(3,'tab:orange')]:
                excluded=top2[:k]; part=avg[~avg.token_id.isin(excluded)]; left_count=int(front[~front.token_id.isin(excluded)]['count'].sum())
                curve=part.groupby('rank_percentile').contribution.sum()*n/left_count
                names=[str(front[front.token_id.eq(t)].display_token.iloc[0]) for t in excluded]
                rem.plot(x,curve.values,marker='.',label='Exclude '+', '.join(names),color=color)
                removal.append(float(curve.iloc[0]))
            rem.plot(x,vocab.values,'k--',label='Whole-vocabulary reference'); rem.axhline(.05,color='gray',ls=':'); rem.legend(fontsize=7)
            rem.set(title=f'{model} | {site} | same fixed DEU ranking',xlabel='Sigma-neutral gradient score-rank percentile (0 = highest)',ylabel='Mean token energy per 5% rank bin',xlim=(0,100))
            matrix=np.stack([avg[avg.token_id.eq(p['token_id'])].sort_values('rank_percentile').token_energy.values for p in positions])
            heat_items.append((ha,matrix,positions,model,site,nl))
            top=peak.iloc[0]; top1pos=float(top.vocabulary_excess); net=float(front.vocabulary_excess.sum()); positives=float(front.vocabulary_excess.clip(lower=0).sum())
            top2excess=float(peak.head(2).vocabulary_excess.sum())
            summaries.append(dict(model=model,module=site,layers=int(nl),all_head5_energy=float(allcurve.iloc[0]),vocabulary_head5_energy=float(vocab.iloc[0]),net_excess=net,
                top1_token=str(top.display_token),top1_count=int(top['count']),top1_excess=top1pos,top1_positive_excess_share=top1pos/positives,
                top2_tokens=' + '.join(peak.head(2).display_token),top2_excess=top2excess,top2_positive_excess_share=top2excess/positives,
                all_head5_excluding_top1=removal[0],all_head5_excluding_top2=removal[1],
                top3_tokens=' + '.join(peak.head(3).display_token),top3_positive_excess_share=float(peak.head(3).vocabulary_excess.sum())/positives,all_head5_excluding_top3=removal[2]))
            front['layers']=nl
            top_records+=front.to_dict('records')
    fig.suptitle('Which input tokens create the leading-rank peak? Exact excess-energy attribution',fontsize=14)
    base.add_reading_guide(fig,[
        'Same ARC brain-protection input and sigma-neutral gradient ranking. Columns = models; top = Up; bottom = Down. Bars average completed layers equally.',
        'Each token bar is (occurrence count / input length) times (its first-bin energy minus the vocabulary first-bin energy); all bars sum to the net input-vocabulary excess.',
        'X is PERCENTAGE POINTS of normalized input energy, not the percent of excess. Red = positive excess; blue = negative; gray = signed sum of all unlisted tokens.',
        'The eight displayed IDs have the largest signed excess. Labels show literal decoded token content and occurrence count: [NL] = newline, [SP] = leading space.',
        'Repeated occurrences share the same static embedding; their frequency weights are added. Per-ID, per-position and per-layer values are preserved in CSV/NPZ.',
        'This exactly attributes a geometric projection statistic. It does not show that changing these prompt tokens would preserve DEU ranks or the model answer.'
    ])
    fig.savefig(OUT/'leading_bin_token_attribution.png',dpi=160); base.plt.close(fig)
    raw_fig.suptitle('Who occupies the most total input-token energy in the first 5% of DEU ranks?',fontsize=14)
    base.add_reading_guide(raw_fig,[
        'Bars are occurrence-count-weighted raw contributions to the all-input average, grouped by exact token ID. They sum to the original first-bin input energy.',
        'X uses percentage points of total normalized input energy, not the percentage of the leading-bin total. Eight largest contributors are shown; gray combines all others.',
        'A frequent token can have a large raw bar without causing excess concentration. Compare the separate vocabulary-subtracted attribution figure to identify the peak drivers.',
        'Labels preserve spaces and line breaks as [SP] and [NL]; xN is the occurrence count. Columns = models; top = Up; bottom = Down; each bar averages layers equally.',
        'The ranking, input embeddings and fixed ARC input are unchanged. This is a static projection decomposition, not a causal ablation of model behavior.'
    ])
    raw_fig.savefig(OUT/'leading_bin_raw_energy_composition.png',dpi=160); base.plt.close(raw_fig)
    removal_fig.suptitle('Does the average still peak when its top contributing token IDs are excluded?',fontsize=14)
    base.add_reading_guide(removal_fig,[
        'Blue = all input positions. Purple excludes the largest excess ID; green excludes the top two IDs; orange excludes the top three. Every occurrence is excluded.',
        'The remaining token positions are re-averaged with weights summing to one. Black dashed = whole vocabulary. Gray dotted 0.05 = equal energy across twenty bins.',
        'X is the SAME fixed sigma-neutral gradient rank in every curve. Y is mean unit-token projection energy per 5% direction bin. All panels share a Y scale.',
        'IDs are chosen post hoc by their across-layer mean first-bin excess above the vocabulary; legend text identifies the exact exclusions in each panel.',
        'This is removal from the PLOTTED AVERAGE only. No input tokens are deleted from a model run; no forward pass, gradient or ranking is recomputed.',
        'A disappearing peak locates which terms create the plotted statistic. It does not establish a causal mechanism, task irrelevance or safe pruning.'
    ])
    removal_fig.savefig(OUT/'peak_token_exclusion_overview.png',dpi=160); base.plt.close(removal_fig)
    vmax=max(float(m.max()) for _,m,*_ in heat_items)*100
    for ha,matrix,positions,model,site,nl in heat_items:
        im=ha.imshow(matrix*100,aspect='auto',origin='upper',extent=(0,100,len(positions)-.5,-.5),vmin=0,vmax=vmax,cmap='magma')
        ha.set_yticks(range(len(positions)),[f"p{p['position']}: {p['label']}" for p in positions],fontsize=6)
        ha.set(title=f'{model} | {site} | {nl} layers',xlabel='Sigma-neutral gradient rank percentile (0 = highest)',ylabel='Actual input token position and decoded token')
    if heat_items: heat_fig.colorbar(im,ax=heat_axes.ravel().tolist(),label='Per-token energy in each rank bin (%)',shrink=.8)
    heat_fig.suptitle('Where does each actual input token place its projection energy?',fontsize=14)
    base.add_reading_guide(heat_fig,[
        'Every row is one real input position in the complete prompt, including the question, answer choices, label letters, colons and line breaks.',
        'X = descending |native first-order contribution| / sigma rank percentile. Cell color = that token\'s unit-vector energy summed over a 5% direction bin, averaged across layers.',
        'All panels use the same color scale in percent. Each row sums to about 100% across twenty bins. Bright early cells identify strongly aligned token vectors.',
        '[SP] preserves a leading space; [NL] preserves a newline. Repeated IDs have identical static vectors and therefore identical rows within a model/module.',
        'Columns = models; top = Up; bottom = Down. These are static embedding projections on a fixed ranking, not contextual activations or causal token importance.'
    ])
    heat_fig.savefig(OUT/'input_position_rank_heatmap.png',dpi=160); base.plt.close(heat_fig)
    write_csv(OUT/'mean_token_rank_contributions.csv',mean_rows); write_csv(OUT/'mean_head_token_contributions.csv',top_records); write_csv(OUT/'peak_driver_summary.csv',summaries)
    write_report(summaries)


def write_report(rows):
    lines=['# Exact token sources of the all-input projection peak','',
        '![Leading-bin excess attribution](leading_bin_token_attribution.png)','',
        '![Excluding peak-driver terms from the average](peak_token_exclusion_overview.png)','',
        '## What is being explained','',
        'This analyzes the same fixed ARC brain-protection input, sigma-neutral native-gradient ranking, input-embedding source and all Up/Down layers. We identify exact token IDs rather than infer their role from word categories. Three models are Qwen3-4B, 8B and official 14B (the prior proxy for requested 13B).','',
        r'For token ID $j$ with occurrence count $n_j$ in $N$ valid input positions, define $e_{j,b}=\sum_{i\in B_b}(\hat e_j^Tq_i)^2$. Then',
        r'$$E_b^{\rm input}=\sum_j\frac{n_j}{N}e_{j,b},\quad C_{j,b}=\frac{n_j}{N}e_{j,b},\quad\Delta_{j,b}=\frac{n_j}{N}(e_{j,b}-E_b^{\rm vocab}).$$','',
        r'$$\sum_j C_{j,b}=E_b^{\rm input},\qquad\sum_j\Delta_{j,b}=E_b^{\rm input}-E_b^{\rm vocab}.$$','',
        'Raw C measures who occupies the leading bin; signed Delta measures who creates excess over the whole-vocabulary reference. We save both, plus excess over the actual bin direction fraction (not an approximate 0.05). All plots keep the original DEU ranking fixed and use equal layer weights. Positive-excess shares divide by the sum of positive contributions, not the net excess, so cancellation cannot create misleading shares above 100%.','',
        '## Main peak drivers','',
        '| Model | Module | Layers | Original first-bin energy | Vocabulary | Largest excess token | Top two IDs | Top-two share of positive excess | First-bin energy excluding top two IDs |',
        '|---|---|---:|---:|---:|---|---|---:|---:|']
    for r in rows:
        lines.append(f"| {r['model']} | {r['module']} | {r['layers']} | {100*r['all_head5_energy']:.2f}% | {100*r['vocabulary_head5_energy']:.2f}% | `{r['top1_token']}` x{r['top1_count']} | `{r['top2_tokens']}` | {100*r['top2_positive_excess_share']:.1f}% | {100*r['all_head5_excluding_top2']:.2f}% |")
    lines += ['',
        'Read [NL] as a newline and [SP] as a literal space. Exact token strings, IDs, counts and positions are saved per model. Exclusions re-average all remaining input positions; the vocabulary reference remains unchanged.','',
        '## Figures and raw records','',
        '- [Excess-energy attribution](leading_bin_token_attribution.png): exact leading-peak drivers, including negative contributions in the remainder.','- [Raw leading-bin composition](leading_bin_raw_energy_composition.png): occurrence-weighted total contributions.','- [Token-exclusion diagnostic](peak_token_exclusion_overview.png): original average versus excluding the one/two/three largest excess IDs from that average.','- [Every actual input position](input_position_rank_heatmap.png): decoded token-by-rank heatmaps with a common color scale.','- [Peak-driver summaries](peak_driver_summary.csv), [all mean token contributions](mean_head_token_contributions.csv), [all mean rank curves](mean_token_rank_contributions.csv).','',
        '## Top-three residual check','',
        '| Model | Module | Three largest excess IDs | Share of positive excess | First-bin energy after excluding all three IDs |',
        '|---|---|---|---:|---:|']
    for r in rows:
        lines.append(f"| {r['model']} | {r['module']} | `{r['top3_tokens']}` | {100*r['top3_positive_excess_share']:.1f}% | {100*r['all_head5_excluding_top3']:.2f}% |")
    lines += ['', '## Validation and limits','',
        'Every unique-token energy vector is checked to sum to one within 1e-3. The count-weighted curves reconstruct the original saved all-token curves to absolute error below 1e-6, and excess contributions reconstruct the input-vocabulary difference. Per-layer CSVs preserve signed and raw contributions for every observed token ID in every rank bin. Compact bin arrays are saved centrally via npz_storage; existing full projections are referenced, not duplicated.','',
        'The exclusion diagnostic removes terms from a static average, not tokens from an LLM input. It does not rerun the model, recompute activations/gradients/ranks, or test answer changes. This is exact accounting of a plotted statistic, not proof of a causal mechanism or pruning safety. The result applies to the fixed prompt; effects of its formatting require separate counterfactual prompt experiments.','']
    (OUT/'report.md').write_text('\n'.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,default=OUT); parser.add_argument('--model',choices=base.MODELS); parser.add_argument('--limit-modules',type=int); parser.add_argument('--report',action='store_true'); args=parser.parse_args()
    OUT=args.out; OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(8)
    if args.report:
        plot_and_report()
        raise SystemExit(0)
    for model in ([args.model] if args.model else base.MODELS): run(model,torch.device('cuda'),args.limit_modules)
    base.save(OUT/'status.json',dict(state='complete')); (OUT/'report_complete').touch()

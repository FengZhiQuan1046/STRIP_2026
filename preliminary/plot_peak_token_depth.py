#!/usr/bin/env python3
"""Plot depth trajectories of exact formatting-token projection energy from cached CSVs."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import input_token_direct_projection as base

SOURCE=base.ROOT/'preliminary/results/20261210_003911_input_token_peak_attribution_v1'
OUT=base.ROOT/'preliminary/results/20261210_005139_input_token_peak_depth_v1'
TOKENS=[('[NL]','Newline [NL]','tab:red'),(':','Colon :','tab:blue'),('[SP]the','Leading-space the','tab:orange')]


def load():
    frames=[]
    for model in base.MODELS:
        d=pd.read_csv(SOURCE/model/'all_head_token_contributions.csv',keep_default_na=False)
        b=pd.read_csv(SOURCE/model/'module_summary.csv')
        d=d[d.display_token.isin([t[0] for t in TOKENS])].merge(b[['layer','module','vocabulary_head5_energy','all_head5_energy','net_head5_excess']],on=['layer','module'],validate='many_to_one')
        d['vocabulary_enrichment']=d.own_head5_energy/d.vocabulary_head5_energy
        d['depth_fraction']=d.layer/d.layer.max()
        frames.append(d)
    return pd.concat(frames,ignore_index=True)


def plot_lines(df,kind,filename):
    fig,axes=base.plt.subplots(2,3,figsize=(18,9),sharey=True)
    for col,model in enumerate(base.MODELS):
        for row,site in enumerate(['up_proj','down_proj']):
            a=axes[row,col]; data=df[df.model.eq(model)&df.module.eq(site)]
            for token,name,color in TOKENS:
                sub=data[data.display_token.eq(token)].sort_values('layer')
                if kind=='energy': y=sub.own_head5_energy*100
                elif kind=='enrichment': y=sub.vocabulary_enrichment
                else: y=sub.vocabulary_excess*100
                a.plot(sub.layer,y,color=color,marker='.',label=name)
            reference=data.drop_duplicates('layer').sort_values('layer')
            if kind=='energy':
                a.plot(reference.layer,reference.vocabulary_head5_energy*100,'k--',label='Whole-vocabulary reference')
                a.axhline(5,color='gray',ls=':',label='Approx. equal-energy reference: 5%')
                ylabel='Token energy in highest-ranked 5% of DEUs (%)'
            elif kind=='enrichment':
                a.axhline(1,color='gray',ls=':',label='Same concentration as vocabulary: 1')
                ylabel='Token energy / whole-vocabulary energy'
            else:
                total=data.groupby('layer').vocabulary_excess.sum()
                a.plot(total.index,total.values*100,color='tab:purple',ls='--',label='Sum of these three token IDs')
                a.plot(reference.layer,reference.net_head5_excess*100,'k:',label='All-input minus vocabulary')
                a.axhline(0,color='gray',lw=.8); ylabel='Contribution to excess (percentage points)'
            last=int(data.layer.max()); ticks=sorted(set(range(0,last+1,5))|{last})
            a.set(title=f'{model} | {site} | layers 0-{last}',xlabel='Layer index (0 = first layer)',ylabel=ylabel,xlim=(0,last)); a.set_xticks(ticks); a.legend(fontsize=7)
    if kind=='energy':
        title='How newline and colon projection energy changes from the first to the last layer'
        notes=[
            'Red = exact standalone newline token [NL]; blue = colon :; orange = the token with a leading space, included as another known peak driver.',
            'X follows model layer index from 0 to the final layer. Y is each unit token vector\'s squared projection energy summed over the top 5% of DEUs in that layer.',
            'Every layer independently sorts |native first-order contribution| / sigma for the same fixed ARC input. Selected direction identities therefore change with layer.',
            'These are PER-TOKEN energies: no repetition factor is included. Newline occurs four times; colon and leading-space the each occur five times in the complete prompt.',
            'Black dashed = whole-vocabulary energy on the same selected directions in each layer. Gray 5% is approximate because discrete rank-bin sizes can differ by one direction.',
            'Columns = models; top = Up detector directions; bottom = Down effector directions. All six panels share a Y scale and show unsmoothed values for every layer.',
            'The embedding vector is fixed across layers. Changes describe alignment with each layer\'s ranked SVD basis, not contextual hidden-state energy flowing through the network.'
        ]
        for a in axes.ravel(): a.set_ylim(bottom=0)
    elif kind=='enrichment':
        title='Depth trajectories after controlling for each layer\'s whole-vocabulary geometry'
        notes=[
            'Red = standalone newline [NL]; blue = colon :; orange = leading-space the. X = layer index, with 0 as the first layer.',
            'Y divides each token\'s top-5%-rank projection energy by the whole-vocabulary energy in those same directions. A ratio of 1 means equal concentration.',
            'The native-gradient score divided by sigma is re-ranked separately in each layer for the same fixed input. No projection is multiplied by sigma.',
            'Frequency is not applied: each curve measures one token ID\'s geometric alignment. All panels share a Y scale; every layer is shown without smoothing.',
            'A peak above 1 persists beyond a shared vocabulary concentration. It does not establish contextual syntax, causal prompt effects or safe DEU pruning.'
        ]
        for a in axes.ravel(): a.set_ylim(bottom=0)
    else:
        title='Which layers receive the largest frequency-weighted excess from these input tokens?'
        notes=[
            'Red = newline; blue = colon; orange = leading-space the. Each contribution is count/N times (token energy minus vocabulary energy), with N = 37 input positions.',
            'X = layer index. Y uses PERCENTAGE POINTS of normalized input energy in the highest-ranked 5% of DEUs, not the percentage of the excess.',
            'Purple dashed = signed sum of the three selected IDs; black dotted = the full input-vocabulary difference over all observed IDs. Other tokens can add or cancel excess.',
            'Newline count = 4; colon count = 5; leading-space the count = 5. These constant weights separate frequency-weighted peak attribution from per-token energy.',
            'The fixed input, static embeddings and per-layer sigma-neutral gradient ranks are reused exactly. Columns = models; top = Up; bottom = Down.',
            'This is an accounting of the plotted projection statistic across depth, not a new forward-pass or causal deletion experiment. All panels share a Y scale.'
        ]
    fig.suptitle(title,fontsize=14); base.add_reading_guide(fig,notes)
    fig.savefig(OUT/filename,dpi=160); base.plt.close(fig)


def heatmaps():
    tables=[]
    for model in base.MODELS:
        d=pd.read_csv(SOURCE/model/'all_rank_token_contributions.csv',keep_default_na=False)
        tables.append(d[d.display_token.isin(['[NL]',':'])])
    data=pd.concat(tables,ignore_index=True)
    for token,name,filename in [('[NL]','Standalone newline [NL]','newline_rank_depth_heatmap.png'),(':','Colon :','colon_rank_depth_heatmap.png')]:
        fig,axes=base.plt.subplots(2,3,figsize=(18,10)); chosen=data[data.display_token.eq(token)]; vmax=chosen.token_energy.max()*100
        for col,model in enumerate(base.MODELS):
            for row,site in enumerate(['up_proj','down_proj']):
                a=axes[row,col]; t=chosen[chosen.model.eq(model)&chosen.module.eq(site)].pivot(index='layer',columns='rank_percentile',values='token_energy').sort_index()
                n=len(t); im=a.imshow(t.values*100,aspect='auto',origin='upper',extent=(0,100,n-.5,-.5),vmin=0,vmax=vmax,cmap='magma')
                ticks=sorted(set(range(0,n,5))|{n-1}); a.set_yticks(ticks)
                a.set(title=f'{model} | {site} | {name}',xlabel='DEU score-rank percentile (0 = highest score)',ylabel='Layer index (0 = first; increases downward)')
        fig.colorbar(im,ax=axes.ravel().tolist(),label='Token energy in each rank bin (%)',shrink=.85)
        fig.suptitle(f'{name}: projection distribution over DEU rank and model depth',fontsize=14)
        base.add_reading_guide(fig,[
            'Each row is one model layer; each column is one 5%-of-directions rank bin. Layer index starts at 0 at the top and increases downward.',
            'X sorts |native first-order contribution| / sigma separately in each layer. Color is that exact unit token vector\'s squared projection energy summed within the bin.',
            'Each row sums to approximately 100% over twenty bins; the line-plot measurement is the leftmost column of this heatmap. No occurrence-count weighting is applied.',
            'Columns = three models; top = Up detector directions; bottom = Down effector directions. All panels within this image share the same unclipped color scale.',
            'Directions differ across layers and rankings are recomputed per layer in the original capture. This does not trace a single direction or a contextual activation through depth.'
        ])
        fig.savefig(OUT/filename,dpi=160); base.plt.close(fig)


def summarize(df):
    rows=[]
    for (model,site,token),d in df.groupby(['model','module','display_token']):
        d=d.sort_values('layer'); y=d.own_head5_energy.values; k=len(y)//3; peak=int(y.argmax()); e=d.vocabulary_enrichment.values
        rows.append(dict(model=model,module=site,token=token,layers=len(d),count=int(d['count'].iloc[0]),first_layer_energy=float(y[0]),last_layer_energy=float(y[-1]),
            minimum_energy=float(y.min()),maximum_energy=float(y.max()),peak_layer=int(d.layer.iloc[peak]),
            first_third_mean_energy=float(y[:k].mean()),last_third_mean_energy=float(y[-k:].mean()),third_size=k,
            depth_energy_spearman=float(spearmanr(d.layer,y).statistic),first_layer_enrichment=float(e[0]),last_layer_enrichment=float(e[-1]),
            energy_peak_enrichment=float(e[peak]),depth_enrichment_spearman=float(spearmanr(d.layer,e).statistic)))
    pd.DataFrame(rows).to_csv(OUT/'depth_summary.csv',index=False)
    return rows


def report(rows):
    lines=['# Newline and colon projection energy across model depth','',
        '![Token energy by layer](token_energy_by_layer.png)','',
        '## Definition and scope','',
        'We reuse the completed fixed-input token attribution experiment. No model inference or new gradient capture is performed. The prompt is the same ARC brain-protection question plus four answer options and Answer:. The plots show all Up/Down layers in Qwen3-4B, 8B and official 14B (the previous proxy for requested 13B).','',
        r'For layer $\ell$, let $B_\ell$ be the highest-ranked 5% direction bin under $|c_{\ell,i}|/\sigma_{\ell,i}$. The primary measurement is',
        r'$$e_{t,\ell}=\sum_{i\in B_\ell}(\hat e_t^Tq_{\ell,i})^2,\qquad R_{t,\ell}=e_{t,\ell}/e_{\mathrm{vocab},\ell}.$$','',
        r'Frequency-weighted excess is $\Delta_{t,\ell}=\frac{n_t}{37}(e_{t,\ell}-e_{\mathrm{vocab},\ell})$, with newline count 4, colon count 5 and leading-space the count 5.','',
        'All plots use static INPUT EMBEDDING vectors. Those vectors do not change with layer; each layer has its own singular-vector basis and independently ranked direction set. Thus these are layer-dependent geometric alignments, not measurements of a contextual token representation accumulating energy through the network. Total energy over ALL directions is about one at every layer; only the distribution among rank bins changes.','',
        '## Broad observations','',
        '- **No universal monotonic depth trend.** 4B Up concentrates newline and colon strongly at the final layer. 8B/14B Up have pronounced early peaks, while newline also becomes strongly concentrated again at the final layer.','- **Down has a recurring near-final peak followed by a final-layer drop.** Newline and colon peak together at layer 31 in 4B, layer 33 in 8B and layer 35 in 14B, before their final layers 35, 35 and 39.','- **The changes are not fully explained by whole-vocabulary geometry.** The normalized curves show substantial enrichment at several peaks. For example, final-layer Up newline enrichment is about 4.91x for 8B and 5.15x for 14B.','- Endpoint comparisons alone can miss the large internal peaks. Inspect the unsmoothed trajectories and peak-layer table; layer correlations below are descriptive and do not prove a monotonic or causal trend.','',
        '## Per-token energy in the leading 5% of DEUs','',
        '| Model | Module | Token | First-layer energy | Last-layer energy | Maximum energy | Peak layer (zero-based) | Early-third mean | Late-third mean |','|---|---|---|---:|---:|---:|---:|---:|---:|']
    for model in base.MODELS:
        for site in ['up_proj','down_proj']:
            for token in ['[NL]',':']:
                r=next(x for x in rows if x['model']==model and x['module']==site and x['token']==token)
                lines.append(f"| {model} | {site} | `{token}` | {100*r['first_layer_energy']:.2f}% | {100*r['last_layer_energy']:.2f}% | {100*r['maximum_energy']:.2f}% | {r['peak_layer']} | {100*r['first_third_mean_energy']:.2f}% | {100*r['last_third_mean_energy']:.2f}% |")
    lines += ['',
        'Early and late phases use the same floor(L/3) number of layers. [NL] denotes the exact standalone newline ID; the different combined question-mark/newline token is not merged with it. Leading-space the is included in the figures and CSV as a supporting comparison.','',
        '## Figures and raw data','',
        '- [Primary per-token energy trajectories](token_energy_by_layer.png): unsmoothed values for every layer; black is the matching vocabulary reference.','- [Vocabulary-normalized trajectories](token_enrichment_by_layer.png): ratios isolate concentration beyond the reference geometry.','- [Frequency-weighted excess contributions](peak_excess_by_layer.png): how much each token contributes to the all-input leading-bin excess at each layer.','- [Newline rank-by-depth heatmap](newline_rank_depth_heatmap.png) and [colon rank-by-depth heatmap](colon_rank_depth_heatmap.png): all twenty rank bins, not only the leading bin.','- [Per-layer selected-token records](per_layer_token_energy.csv), [summary statistics](depth_summary.csv), [source experiment report](../20261210_003911_input_token_peak_attribution_v1/report.md).','',
        '## Interpretation limits','',
        'The high-ranking direction set changes in each layer. These curves do not trace an identical DEU across layers and do not establish links or dependence between DEUs. The sigma normalization removes an explicit local score factor, not all indirect weight dependence. Token-vector concentration alone cannot show why the model learned this geometry, whether formatting causes answer changes, or which DEUs are safe to prune. There is only one fixed input; none of these depth patterns has been validated across tasks here.','']
    (OUT/'report.md').write_text('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=OUT); a=p.parse_args(); OUT=a.out; OUT.mkdir(parents=True,exist_ok=True)
    base.save(OUT/'status.json',dict(state='plotting_cached_results'))
    df=load(); assert len(df)==3*(72+72+80)
    assert set(df.token_id)=={198,25,279}
    df.to_csv(OUT/'per_layer_token_energy.csv',index=False)
    plot_lines(df,'energy','token_energy_by_layer.png'); plot_lines(df,'enrichment','token_enrichment_by_layer.png'); plot_lines(df,'excess','peak_excess_by_layer.png')
    heatmaps(); rows=summarize(df); report(rows)
    base.save(OUT/'status.json',dict(state='complete',models=3,layers_modules=224,selected_token_rows=len(df),mode='CPU plotting of cached GPU1 experiment results; no new inference'))
    (OUT/'report_complete').touch(); print('All token-depth figures and report complete',flush=True)

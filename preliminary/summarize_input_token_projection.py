#!/usr/bin/env python3
"""Summarize completed projection experiments without new model inference."""
from pathlib import Path
import csv
import numpy as np
import pandas as pd
import input_token_direct_projection as base

ROOT=base.ROOT/'preliminary/results/20261209_202934_input_token_projection_sigma_neutral_v1'
OUT=ROOT/'trend_analysis'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    all_stats=pd.read_csv(ROOT/'all_comparison_statistics.csv')
    stats=all_stats[all_stats.source.eq('input_embedding') & all_stats.family.eq('native_gradient_all_positions') & all_stats['mode'].eq('sigma_neutral')]
    fig,axes=base.plt.subplots(2,3,figsize=(18,9),sharex=True,sharey=True)
    x=(np.arange(20)+.5)*5; rows=[]
    for col,model in enumerate(base.MODELS):
        for row,site in enumerate(['up_proj','down_proj']):
            paths=sorted((ROOT/model).glob(f'layer_*_{site}/input_embedding/native_gradient_all_positions_sigma_neutral/fixed_input_bins.csv'))
            tables=[pd.read_csv(p) for p in paths]
            means=pd.concat(tables).groupby('rank_percentile').mean()
            a=axes[row,col]
            for key,label,color in [('all_energy','All input positions','tab:blue'),('unique_energy','Unique input token IDs','tab:purple'),('key_energy','TF-IDF keyword pieces','tab:orange'),('vocabulary_energy','Whole vocabulary','black')]:
                a.plot(x,means[key],color=color,marker='.' if color!='black' else None,ls='--' if color=='black' else '-',label=label)
            a.axhline(.05,color='gray',ls=':',label='Equal-energy baseline: 0.05')
            a.set(title=f'{model} | {site} | mean of {len(paths)} layers',xlabel='Sigma-neutral gradient score-rank percentile (0 = highest)',ylabel='Energy share per 5%-of-directions bin',xlim=(0,100))
            a.legend(fontsize=8)
            selected=stats[stats.model.eq(model)&stats.module.eq(site)]
            key_stats=selected[selected.metric.eq('key_energy')]
            row_data=dict(model=model,module=site,layers=len(paths),**{key:float(means[key].iloc[0]) for key in ['all_energy','unique_energy','key_energy','vocabulary_energy','all_enrichment','key_enrichment']},
                keyword_head10_energy_layer_median=float(key_stats.head10_total_energy.median()),
                keyword_enrichment_rho_layer_median=float(selected[selected.metric.eq('key_enrichment')].rho.median()))
            rows.append(row_data)
    fig.suptitle('Broad trends after removing the explicit singular-value factor from gradient ranking',fontsize=14)
    base.add_reading_guide(fig,[
        'All panels use the same retained ARC brain-protection input. Top row = Up detector directions; bottom row = Down effector directions. Columns are three models.',
        'X sorts |native first-order contribution| / sigma in descending order. Y sums unchanged squared unit-token projections within each 5% bin; twenty bins sum to about one.',
        'Blue averages all input positions, including repetitions. Purple gives every distinct input token ID equal weight. Orange uses independently selected TF-IDF keyword pieces.',
        'Black dashed averages all non-special vocabulary IDs equally. Gray dotted 0.05 is equal energy across twenty bins. All panels share the same Y scale.',
        'Each line averages completed layers equally. Cross-layer variation is omitted here to expose broad trends; inspect the original per-layer figures for exceptions.',
        'The leading-bin peak for all tokens weakens for unique IDs and mostly disappears for keywords. This does not identify which exact token category causes the difference.',
        'The ranking was computed for one fixed input. These are static token-vector projections, not task-wide contextual semantics, causal importance or pruning validation.'
    ])
    fig.savefig(OUT/'sigma_neutral_all_token_overview.png',dpi=160); base.plt.close(fig)
    with (OUT/'front_bin_summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    cross=pd.read_csv(ROOT/'cross_layer_summary.csv')
    lines=['# Broad trends in completed input-token projection experiments','',
        'All three models are complete: 36 layers for Qwen3-4B and 8B, 40 for Qwen3-14B; both Up and Down. The conclusions below primarily concern the input-embedding source and the sigma-neutral native-gradient ranking for the same fixed ARC input.','',
        '![All-token versus keyword overview](sigma_neutral_all_token_overview.png)','',
        '## 1. Keyword energy has no stable decreasing rank trend','',
        'Across-layer mean keyword curves remain close to 0.05 per 5% rank bin. Median energy captured by the top 10% of directions is approximately 10%, rather than a large majority. This near-uniform aggregate should not be read as uniformity in every layer; individual layer head-10% energy ranges from about 9.23% to 13.81%.','',
        '| Model | Module | Median keyword-enrichment rho, original rank | Median keyword-enrichment rho, sigma-neutral rank | Median keyword energy in top 10% |',
        '|---|---|---:|---:|---:|']
    for row in rows:
        c=cross[cross.model.eq(row['model']) & cross.module.eq(row['module'])]
        original=float(c[c['mode'].eq('original')].median_keyword_enrichment_rho.iloc[0])
        lines.append(f"| {row['model']} | {row['module']} | {original:.4f} | {row['keyword_enrichment_rho_layer_median']:.4f} | {100*row['keyword_head10_energy_layer_median']:.2f}% |")
    lines += ['', 'Positive rho would support greater keyword enrichment in high-scoring directions. The small magnitudes and mixed signs do not establish such a transferable monotone pattern. The negative result also persists under centering and the alternative Down direct-logit rank in the saved statistics; weak correlations are not treated as exact equality or evidence of no relationship.','',
        '## 2. All-input tokens show a leading-rank peak that keywords largely lack','',
        'After explicit sigma normalization, every model/module average has elevated all-position energy in the first 5% bin. The peak weakens when repeated token IDs receive equal weight, and is much smaller or absent for the keyword subset.','',
        '| Model | Module | All positions: first 5% | Unique IDs: first 5% | Keywords: first 5% | Vocabulary: first 5% |',
        '|---|---|---:|---:|---:|---:|']
    for row in rows:
        vals=' | '.join(f'{100*row[k]:.2f}%' for k in ['all_energy','unique_energy','key_energy','vocabulary_energy'])
        lines.append(f"| {row['model']} | {row['module']} | {vals} |")
    lines += ['',
        'For 8B Up, for example, the leading bin carries 7.31% of all-position energy, 6.00% for unique IDs, 5.03% for keywords and 5.02% for the vocabulary. Therefore the all-token peak is not entirely explained by the vocabulary reference, but it is also not evidence that the selected semantic keywords are concentrated there. Repetition demonstrably changes the aggregate. Which token categories account for the remaining difference has not been isolated.','',
        '## 3. Head-and-tail peaks are not a universal pruning law','',
        'Changing from the original score to the score divided by sigma reorders directions and changes endpoint patterns. In the sigma-neutral all-token average, leading-rank concentration is clearer than tail-rank concentration. Keyword averages remain mostly flat. Specific U-shaped examples cannot be generalized to every model, layer or score definition. The pure singular-value ordering is a different reference ordering and is not removed by merely normalizing projection vectors.','',
        '## 4. Implication for a pruning method','',
        'These results do not support pruning later DEUs on the grounds that they represent progressively less input-keyword content. Small singular value, small first-order contribution, small embedding projection and causal dispensability are different quantities. The stable observation here is the separation between all-token concentration and weak keyword concentration. It motivates checking token/category contributions and context-dependent interventions before using either projection metric as a pruning criterion. These experiments alone do not establish distributed semantic encoding or prove that grouping is superior.','',
        '## Limits and evidence','',
        'The ranking comparison uses one fixed ARC input, although the preceding singular-value-rank experiment reused 128 inputs across eight datasets. Those 128 inputs do not turn this new gradient-ranking result into an eight-task validation. Removing the explicit local sigma factor does not erase indirect weight dependence of activations and gradients. Static embedding alignment is not contextual semantic representation or causal importance. Cross-layer summaries can conceal layer-specific effects.','',
        '[Front-bin data](front_bin_summary.csv), [full experiment report](../report.md), [all comparison statistics](../all_comparison_statistics.csv), [cross-layer keyword summaries](../cross_layer_summary.csv).','']
    (OUT/'findings.md').write_text('\n'.join(lines))
    print('Saved',OUT/'findings.md')

if __name__=='__main__': main()

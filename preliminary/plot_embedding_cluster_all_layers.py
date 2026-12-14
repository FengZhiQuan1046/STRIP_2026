#!/usr/bin/env python3
"""Aggregate all completed lexical embedding-cluster layers without model inference."""
import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from analyze_format_token_attention import ROOT, MODELS, read, save, finish, plt

SOURCE = ROOT/'preliminary/results/20261208_225657_token_cluster_basis_v1'
FAMILIES = [('raw','Raw inverse coordinates','#1f77b4'),
            ('stable','Truncated-inverse coordinates','#ff7f0e'),
            ('projection','Centroid dot products','#2ca02c')]
STRATA = [('all','All SVD directions','#444444','-'),
          ('head','Leading 10% of SVD ranks','#1f77b4','-'),
          ('middle','Middle 25–75% of SVD ranks','#ff7f0e','--'),
          ('tail','Final 10% of SVD ranks','#2ca02c',':')]
BASE_NOTES = [
    'Columns are Qwen3-4B/8B/14B; top row = Up detector directions, bottom row = Down effector directions. Up and Down are kept separate.',
    'Cluster coordinates expand each native hidden-space singular direction in the centered/normalized INPUT-embedding centroid dictionary. The dictionary is oblique; coefficient shares are NOT physical projection energy.',
    'SVD rank means descending singular value, not input-conditioned DEU score. Cluster IDs are model-specific and are not aligned across models.',
    'All completed layers are used: 36 for 4B/8B and 40 for 14B. Layer plots show every layer without smoothing; averaging never combines Up with Down or combines model sizes.',
    'Raw inverse uses rcond=1e-10; stable inverse truncates at rcond=1e-4. Centroid dot products are alignment controls, not equivalent vector-expansion coefficients.',
    'These are re-plots of cached measurements. No clustering, model inference, training, or GPU work is performed; coordinates alone do not certify semantics or pruning safety.']


def aggregate(out):
    rank_rows=[]; depth_rows=[]; control_rows=[]; input_rows=[]; selections={}; audits=[]
    for name in MODELS:
        root=SOURCE/name
        meta=read(root/'metadata.json'); summaries=read(root/'summary.json')
        expected=40 if name=='Qwen3-14B' else 36
        assert not meta['smoke'] and len(summaries)==expected*2
        selections[name]=read(SOURCE/'input_tfidf'/name/'selection.json')
        null=read(root/'random_direction_null.json')
        qmap=pd.read_csv(root/'module_summary.csv')
        total=0
        for module in summaries:
            layer=module['layer']; site=module['module']; path=root/f'layer_{layer:02d}_{site}'
            df=pd.read_csv(path/'direction_metrics.csv')
            tf=pd.read_csv(path/'input_tfidf_cluster_curve.csv')
            assert len(df)==module['directions']==len(tf)
            assert np.array_equal(df['rank'],np.arange(len(df)))
            assert np.array_equal(df['rank'],tf['rank'])
            assert np.allclose(df.singular_value,tf.singular_values,rtol=2e-5,atol=1e-7)
            # Integer bins follow the original 20 equal-fraction rank-band convention.
            bins=np.minimum(19,np.arange(len(df))*20//len(df))
            metrics={'top1_l1_share':df.top_l1_share.to_numpy(),
                     'top1_coefficient_square_share':df.top_l2_share.to_numpy(),
                     'normalized_entropy':df.normalized_entropy.to_numpy(),
                     'positive_top20_purity':df.positive_top20_cluster_purity.to_numpy(),
                     'negative_top20_purity':df.negative_top20_cluster_purity.to_numpy(),
                     'raw_dominance_fraction':df.coordinate_dominant.to_numpy(dtype=float),
                     'stable_dominance_fraction':df.stable_dominant.to_numpy(dtype=float),
                     'input_cluster_raw_share':tf.raw_share.to_numpy(),
                     'input_cluster_stable_share':tf.stable_share.to_numpy()}
            for band in range(20):
                mask=bins==band
                for metric,values in metrics.items():
                    rank_rows.append(dict(model=name,module=site,layer=layer,rank_bin=band,
                        rank_percentile=2.5+5*band,directions=int(mask.sum()),metric=metric,value=float(values[mask].mean())))
            fraction=df.rank_fraction.to_numpy()
            for stratum,_,_,_ in STRATA:
                mask=(np.ones(len(df),bool) if stratum=='all' else fraction<.1 if stratum=='head'
                      else (fraction>=.25)&(fraction<.75) if stratum=='middle' else fraction>=.9)
                assert mask.any()
                for metric,values in metrics.items():
                    depth_rows.append(dict(model=name,module=site,layer=layer,stratum=stratum,
                        directions=int(mask.sum()),metric=metric,value=float(values[mask].mean())))
            for family,_,_ in FAMILIES:
                rates=module['rates'][family]; continuity=module['continuity'][family]
                mass=module['key_cluster_mass'][family]
                q=qmap[qmap.layer.eq(layer)&qmap.module.eq(site)&qmap.coordinate_type.eq(family)]
                assert len(q)==1
                control_rows.append(dict(model=name,module=site,layer=layer,coordinate_family=family,
                    median_top1_l1_share=rates['median_top_l1'],dominant_count=rates['dominant_count'],
                    dominant_fraction=rates['dominant_fraction'],directions=len(df),
                    adjacent_magnitude_cosine=continuity['adjacent_magnitude_cosine'],
                    within_band_shuffled_mean=continuity['within_band_null_mean'],
                    continuity_excess=continuity['adjacent_magnitude_cosine']-continuity['within_band_null_mean'],
                    continuity_BH_q=float(q.within_model_coordinate_family_BH_q.iloc[0]),
                    middle_key_mass=mass['middle_key_mass'],middle_key_null_mean=mass['size_matched_null_mean'],
                    middle_key_mass_ratio=mass['middle_key_mass']/mass['size_matched_null_mean'],
                    random_direction_mean_top1_l1=null.get(family,{}).get('top_l1_share'),
                    basis_clusters=int(meta['clusters'])))
            input_rows.append(dict(model=name,module=site,layer=layer,cluster=selections[name]['cluster'],
                    matched_words=', '.join(selections[name]['matched_input_words']),directions=len(tf),
                    raw_mean_share=float(tf.raw_share.mean()),stable_mean_share=float(tf.stable_share.mean())))
            total+=len(df)
        audits.append(dict(model=name,layer_modules=len(summaries),layers=expected,direction_records=total,
                           clusters=meta['clusters'],basis_condition=read(root/'basis_seed17.json')['condition_number'],
                           selected_input_cluster=selections[name]['cluster'],source=str(root.relative_to(ROOT))))
        print(name, len(summaries),'layer/modules aggregated; rank means and controls verified',flush=True)
    rank=pd.DataFrame(rank_rows); depth=pd.DataFrame(depth_rows); controls=pd.DataFrame(control_rows)
    rank.to_csv(out/'per_layer_rank_bin_means.csv',index=False)
    depth.to_csv(out/'per_layer_rank_stratum_means.csv',index=False)
    controls.to_csv(out/'per_layer_controls.csv',index=False)
    pd.DataFrame(input_rows).to_csv(out/'input_selected_cluster_per_layer.csv',index=False)
    means=rank.groupby(['model','module','rank_bin','rank_percentile','metric'],as_index=False).agg(
        mean=('value','mean'),p10=('value',lambda a:a.quantile(.1)),p90=('value',lambda a:a.quantile(.9)),
        layers=('layer','nunique'))
    means.to_csv(out/'cross_layer_rank_means.csv',index=False)
    summary=depth.groupby(['model','module','stratum','metric'],as_index=False).agg(mean=('value','mean'),layers=('layer','nunique'))
    summary.to_csv(out/'cross_layer_summary.csv',index=False)
    save(out/'provenance.json',dict(source=str(SOURCE.relative_to(ROOT)),models=audits,
          averaging='First mean directions within each layer/rank bin, then average layers equally. No averaging of raw coefficient signs, cluster IDs, or representative token text.',
          selected_clusters=selections))
    return means,depth,controls,selections,audits


def grid(title,filename,out,draw,notes):
    fig,axes=plt.subplots(2,3,figsize=(18,8),sharey=False)
    for col,name in enumerate(MODELS):
        for row,site in enumerate(['up_proj','down_proj']):
            axis=axes[row,col]
            draw(axis,name,site)
            # Include later-added controls and the complete layer-variation bands.
            # Setting a lower limit in average() otherwise freezes the upper limit.
            values=[np.asarray(line.get_ydata(),dtype=float).ravel() for line in axis.lines]
            for collection in axis.collections:
                values.extend(path.vertices[:,1] for path in collection.get_paths())
            finite=np.concatenate(values)
            finite=finite[np.isfinite(finite)]
            if len(finite):
                low=float(finite.min()); high=float(finite.max())
                pad=max(high-low,abs(high)*.05,1e-8)*.08
                bottom=0 if axis.get_ylim()[0]==0 and low>=0 else low-pad
                axis.set_ylim(bottom,high+pad)
            axis.set_title(f'{name} | {site}')
            axis.grid(alpha=.2); axis.legend(fontsize=7)
    finish(fig,out/filename,BASE_NOTES+notes,title=title)


def draw_all(out,means,depth,controls,selections):
    def average(axis,name,site,metric,label,color):
        d=means[means.model.eq(name)&means.module.eq(site)&means.metric.eq(metric)].sort_values('rank_percentile')
        axis.plot(d.rank_percentile,d['mean']*100,'.-',label=label,color=color)
        axis.fill_between(d.rank_percentile,d.p10*100,d.p90*100,color=color,alpha=.13)
        axis.set(xlabel='SVD rank percentile (0 = largest singular value)',xlim=(0,100)); axis.set_ylim(bottom=0)
    def rank_share(axis,name,site):
        average(axis,name,site,'top1_l1_share','Mean top-cluster absolute-coordinate share','tab:blue')
        null=read(SOURCE/name/'random_direction_null.json')['raw']['top_l1_share']
        axis.axhline(null*100,color='black',ls='--',label='Isotropic-direction mean, same raw inverse')
        axis.set_ylabel('Largest-cluster absolute-coordinate share (%)')
    grid('Across-layer mean cluster concentration versus SVD rank','mean_cluster_share_by_svd_rank.png',out,rank_share,[
        'X divides the full SVD sequence into twenty 5%-rank bins. Blue first averages top-cluster |c|/sum|c| within each layer/bin, then averages layers equally.',
        'The blue band spans the 10th–90th percentiles of layer-bin means; it is layer variation, not a confidence interval. Black is a same-inverse isotropic-direction control.',
        'Only raw-coordinate rank curves are present in the saved direction CSVs; stable and centroid controls are shown separately in the layer-control figure.'])
    def purity(axis,name,site):
        average(axis,name,site,'positive_top20_purity','Positive top-20 token cluster purity','tab:red')
        average(axis,name,site,'negative_top20_purity','Negative top-20 token cluster purity','tab:blue')
        axis.set_ylabel('Largest same-cluster fraction in a token list (%)')
    grid('Across-layer mean lexical token-list cluster purity','mean_token_purity_by_svd_rank.png',out,purity,[
        'Each sign supplies its own top-20 lexical token list. Purity is the largest fraction of that list assigned to a single cluster.',
        'Lines average directions within each rank bin and then layers equally. Shading is the 10th–90th percentile across layers, not uncertainty from independent trials.',
        'This is cluster-list concentration, not a NaNA judge score. Cluster sizes restrict attainable purity; no interpretability percentage is inferred.'])
    def raw_depth(axis,name,site):
        for stratum,label,color,style in STRATA:
            d=depth[depth.model.eq(name)&depth.module.eq(site)&depth.metric.eq('top1_l1_share')&depth.stratum.eq(stratum)].sort_values('layer')
            axis.plot(d.layer,d.value*100,style,marker='.',label=label,color=color)
        null=read(SOURCE/name/'random_direction_null.json')['raw']['top_l1_share']
        axis.axhline(null*100,color='gray',ls='--',label='Isotropic-direction mean, same raw inverse')
        axis.set(xlabel='Layer index (0 = first)',ylabel='Mean largest-cluster absolute-coordinate share (%)')
    grid('Cluster concentration at every layer: all and selected SVD-rank ranges','cluster_share_by_layer.png',out,raw_depth,[
        'X is actual model depth. Each colored point is the arithmetic mean over directions in the named SVD-rank range, not a motif or cluster index.',
        'Leading 10%, middle 25–75%, and final 10% refer to singular-value rank WITHIN each layer, not shallow/middle/deep model layers. Black uses all directions.'])
    def control_depth(axis,name,site):
        for family,label,color in FAMILIES:
            d=controls[controls.model.eq(name)&controls.module.eq(site)&controls.coordinate_family.eq(family)].sort_values('layer')
            axis.plot(d.layer,d.median_top1_l1_share*100,'.-',label=label,color=color)
        axis.set(xlabel='Layer index (0 = first)',ylabel='Within-layer median largest-cluster share (%)')
    grid('Layer-wise numerical controls for cluster-coordinate concentration','coordinate_controls_by_layer.png',out,control_depth,[
        'Each point is the saved within-layer MEDIAN across directions, rather than the mean in the separate mean-share plots.',
        'Raw/stable are two vector-expansion inverses. Green uses centroid dot-product magnitudes normalized across centroids, which is an alignment diagnostic. Their discrepancies reveal sensitivity to the coordinate construction.'])
    def continuity(axis,name,site):
        for family,label,color in FAMILIES:
            d=controls[controls.model.eq(name)&controls.module.eq(site)&controls.coordinate_family.eq(family)].sort_values('layer')
            axis.plot(d.layer,d.continuity_excess,'.-',label=label,color=color)
        axis.axhline(0,color='gray',ls=':',label='No excess over shuffled order')
        axis.set(xlabel='Layer index (0 = first)',ylabel='Adjacent-rank cosine minus shuffled mean')
    grid('Extra continuity of adjacent SVD-rank cluster profiles at each layer','rank_continuity_excess_by_layer.png',out,continuity,[
        'Within EACH layer, compute the cosine between absolute coordinate profiles at neighboring SVD ranks, then subtract the mean after shuffling within ten rank bands.',
        'X is model layer, but Y tests continuity ALONG SVD RANK inside that layer; it does not test whether the same DEU persists between layers.',
        'Positive means above the shuffled reference. Saved within-model/family BH q-values are exported in per_layer_controls.csv; a positive point alone is not statistical evidence.'])
    def key_mass(axis,name,site):
        for family,label,color in FAMILIES:
            d=controls[controls.model.eq(name)&controls.module.eq(site)&controls.coordinate_family.eq(family)].sort_values('layer')
            axis.plot(d.layer,d.middle_key_mass_ratio,'.-',label=label,color=color)
        axis.axhline(1,color='gray',ls=':',label='Same as random key-cluster sets')
        axis.set(xlabel='Layer index (0 = first)',ylabel='Middle-rank key-cluster mass / matched-null mean')
    grid('Do leading-rank key clusters remain enriched in middle SVD ranks?','middle_rank_key_cluster_enrichment_by_layer.png',out,key_mass,[
        'Each layer selects its OWN key clusters from the leading 10% of directions token lists. Y divides their coordinate mass in middle ranks 25–75% by the mean of size-matched random cluster sets.',
        'A ratio of 1 is the within-layer null reference. Layer-specific key sets may differ; their IDs are not treated as identical features across depth.',
        'This figure uses the saved exact middle-rank tests. Raw/stable use absolute coordinate shares; green is the corresponding normalized centroid-alignment control.'])
    def selected_rank(axis,name,site):
        for metric,label,color in [('input_cluster_raw_share','Raw inverse','tab:blue'),('input_cluster_stable_share','Truncated inverse','tab:orange')]:
            average(axis,name,site,metric,label,color)
        clusters=read(SOURCE/name/'metadata.json')['clusters']
        axis.axhline(100/clusters,color='gray',ls=':',label='Equal-coordinate-share reference: 1/K')
        words=', '.join(selections[name]['matched_input_words'])
        axis.set_ylabel(f'Selected-cluster absolute share (%)\nC{selections[name]["cluster"]}: {words}')
    grid('Across-layer mean curves for the fixed-input TF-IDF-selected cluster','input_selected_cluster_mean_by_svd_rank.png',out,selected_rank,[
        'One lexical cluster is selected independently of SVD curves using the fixed ARC input and background TF-IDF-style scores, then held FIXED across all layers and both modules of each model.',
        'The selected clusters differ across models: matched words are brain (4B), skeletal (8B), and protect (14B). These are not matched semantic concepts across model sizes.',
        'X is SVD-rank percentile. Lines average the selected cluster absolute-coordinate shares across layers; shading is 10th–90th percentile layer variation. Gray 1/K is only an equal-coordinate reference, not a statistical null.',
        'Selection had tied top scores resolved by the original deterministic rule. Input lexical relevance is not evidence that the selected cluster is causally necessary.'])
    def selected_depth(axis,name,site):
        for metric,label,color in [('input_cluster_raw_share','Raw inverse','tab:blue'),('input_cluster_stable_share','Truncated inverse','tab:orange')]:
            for stratum,style,range_label in [('all','-','all SVD ranks'),('head','--','leading 10% SVD ranks')]:
                d=depth[depth.model.eq(name)&depth.module.eq(site)&depth.metric.eq(metric)&depth.stratum.eq(stratum)].sort_values('layer')
                axis.plot(d.layer,d.value*100,style,marker='.',color=color,label=f'{label}: {range_label}')
        clusters=read(SOURCE/name/'metadata.json')['clusters']
        axis.axhline(100/clusters,color='gray',ls=':',label='Equal-coordinate-share reference: 1/K')
        words=', '.join(selections[name]['matched_input_words'])
        axis.set(xlabel='Layer index (0 = first)',ylabel=f'Mean selected-cluster absolute share (%)\nC{selections[name]["cluster"]}: {words}')
    grid('Fixed-input cluster coordinate shares across every model layer','input_selected_cluster_share_by_layer.png',out,selected_depth,[
        'X is actual layer. Solid lines average the fixed input-selected cluster share over ALL directions in that layer; dashed lines average only the leading 10% of SVD ranks.',
        'Blue is raw inverse and orange is truncated inverse. The same cluster is retained across layers within each model; model-specific selected words appear on the Y labels.',
        'Gray 1/K is the equal-coordinate reference, not a whole-vocabulary projection-energy reference. This clustering experiment has no directly comparable all-input-token energy curve.'])


def report(out,controls,audits):
    figures=[('mean_cluster_share_by_svd_rank.png','Cross-layer mean largest-cluster share versus SVD rank'),
        ('mean_token_purity_by_svd_rank.png','Cross-layer mean positive/negative token-list purity'),
        ('cluster_share_by_layer.png','Mean cluster concentration versus model layer'),
        ('coordinate_controls_by_layer.png','Raw/stable/centroid numerical controls versus layer'),
        ('rank_continuity_excess_by_layer.png','Within-layer SVD-rank continuity above shuffled reference'),
        ('middle_rank_key_cluster_enrichment_by_layer.png','Middle-rank reuse of layer-specific key clusters'),
        ('input_selected_cluster_mean_by_svd_rank.png','Cross-layer mean fixed-input cluster rank curves'),
        ('input_selected_cluster_share_by_layer.png','Fixed-input cluster shares versus layer')]
    lines=['# Embedding-cluster experiment: all-layer averages and depth curves','',
        'This is a plotting/aggregation extension of the completed token-cluster embedding-basis experiment. All 224 layer/module results are included. No model inference, clustering or training is repeated. Original per-layer figures and raw results remain unchanged.','',
        '## Figure index','', '| Figure | X-axis |', '|---|---|']
    for filename,title in figures:
        axis='SVD rank percentile, with an equal-layer mean' if 'by_svd_rank' in filename else 'Actual zero-based model layer'
        lines.append(f'| [{title}]({filename}) | {axis} |')
    lines+=['','## Averaging and definitions','',
        r'For raw expansion coefficients $c_{ki}$, the largest-cluster share is $s_i=\max_k|c_{ki}|/\sum_k|c_{ki}|$. Rank-bin means are computed separately in every layer, then averaged with equal layer weights: $\bar s_b=L^{-1}\sum_\ell |B_{\ell b}|^{-1}\sum_{i\in B_{\ell b}}s_{\ell i}$. Shaded ranges are the 10th–90th percentiles of layer-bin means, not confidence intervals.', '',
        'All rank curves use twenty 5%-rank bins. Percentile 0 means the largest singular value. A direction in one layer is not aligned with a same-numbered direction in another layer; only scalar rank-profile summaries are averaged. Up/Down and different model sizes are never pooled.','',
        'Per-layer numerical-control curves show within-layer medians, explicitly named in their axes, because these are the exact saved statistics for all three coordinate families. Raw mean concentration curves are calculated from the complete per-direction CSV and are separate.','',
        'The centroid dictionary is nonorthogonal. Coefficient-square and absolute-coordinate shares are not physical projection energy. Raw/stable expansion coefficients and centroid dot products are different measurements. No all-input-token energy reference is added to a cluster-coordinate chart because it has a different definition.','',
        'The input-specific TF-IDF-selected cluster is constant over layers within a model but differs across models. Leading-rank key-cluster sets in the continuity test, by contrast, can change from layer to layer. Cluster IDs and representative tokens are not averaged across models or changing key sets.','',
        '## Completeness and strict dominance','',
        '| Model | Layers | Layer/modules | Directions | Clusters | Basis condition |',
        '|---|---:|---:|---:|---:|---:|']
    for a in audits:
        lines.append(f'| {a["model"]} | {a["layers"]} | {a["layer_modules"]} | {a["direction_records"]:,} | {a["clusters"]:,} | {a["basis_condition"]:.3g} |')
    lines+=['','Dominance requires top absolute-coordinate share >=0.50 and top/second absolute coefficient >=2. The saved raw/stable/projection dominance counts remain zero throughout this run. This means the prespecified coordinate criterion did not pass; it does not prove the absence of interpretable features.','',
            '| Model | Module | Coordinate family | Dominant / all directions | Layers with continuity BH q < .05 |',
            '|---|---|---|---:|---:|']
    for (name,site,family),d in controls.groupby(['model','module','coordinate_family']):
        lines.append(f'| {name} | {site} | {family} | {int(d.dominant_count.sum())} / {int(d.directions.sum())} | {int((d.continuity_BH_q<.05).sum())} / {len(d)} |')
    lines+=['','## Figures','']
    for filename,title in figures:
        lines += [f'### {title}', '', f'![{title}]({filename})','']
    lines+=['## Exported data','',
        '[Per-layer/rank-bin means](per_layer_rank_bin_means.csv), [cross-layer rank means and variation](cross_layer_rank_means.csv), [per-layer rank-range means](per_layer_rank_stratum_means.csv), [cross-layer summary](cross_layer_summary.csv), [numerical/continuity controls](per_layer_controls.csv), [fixed-input cluster per layer](input_selected_cluster_per_layer.csv), [provenance](provenance.json).','',
        'The source experiment is `'+str(SOURCE.relative_to(ROOT))+'`. Full exact original SVD/cluster data remain in central ignored NPZ storage. The new plots use only saved CSV/JSON scalars and full per-direction CSV rows, avoiding new large arrays. No causal pruning, task-generalization or interpretability advantage is inferred from these descriptive averages.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'preliminary/results'/
        (datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S')+'_embedding_cluster_all_layers_v1'))
    args=parser.parse_args(); out=args.out; out.mkdir(parents=True,exist_ok=True)
    save(out/'status.json',dict(state='aggregating_cached_results'))
    means,depth,controls,selections,audits=aggregate(out)
    draw_all(out,means,depth,controls,selections)
    report(out,controls,audits)
    save(out/'status.json',dict(state='complete',models=MODELS,layer_modules=224,figures=8))
    (out/'report_complete').touch()
    (ROOT/'preliminary/embedding_cluster_all_layers_latest.txt').write_text(str(out)+'\n')
    print(out,flush=True)


if __name__=='__main__':
    main()

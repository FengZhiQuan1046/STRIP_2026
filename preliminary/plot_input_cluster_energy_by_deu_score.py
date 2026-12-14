#!/usr/bin/env python3
"""Actual input-cluster energy by input-dependent DEU score and model depth."""
import argparse
from datetime import datetime
import gc
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from analyze_format_token_attention import ROOT, MODELS, read, save, finish, plt, npz_path

CLUSTERS=ROOT/'preliminary/results/20261208_225657_token_cluster_basis_v1'
SCORES=ROOT/'preliminary/results/20261209_040236_cluster_rank_patterns_v1'
DEPTH=[('shallow','Shallow layers','#1f77b4'),('middle','Middle layers','#ff7f0e'),('deep','Deep layers','#2ca02c')]
ORDERS=[('absolute','Absolute native DEU contribution'),('sigma_neutral','Absolute DEU contribution / sigma'),('signed','Signed native DEU contribution')]
ENERGIES=[('cluster_span','Input-cluster subspace energy'),('centroid_mean','Input-frequency-weighted centroid energy')]


@torch.inference_mode()
def process_model(name,out):
    folder=out/name;folder.mkdir(parents=True,exist_ok=True)
    meta=read(CLUSTERS/name/'metadata.json')
    modules=read(CLUSTERS/name/'summary.json')
    layers=40 if name=='Qwen3-14B' else 36
    assert len(modules)==2*layers and not meta['smoke']
    with np.load(npz_path(CLUSTERS/'input_tfidf'/name/'tfidf_counts.npz')) as z:
        counts=z['input_counts'].copy()
    ids=np.flatnonzero(counts>0)
    with np.load(npz_path(CLUSTERS/name/'basis_seed17.npz')) as z:
        centers=z['centers'][ids].astype(np.float64)
    centers/=np.linalg.norm(centers,axis=1,keepdims=True)
    weights=counts[ids].astype(float);weights/=weights.sum()
    matrix=torch.tensor(centers.T,device='cuda:0',dtype=torch.float64)
    u,s,_=torch.linalg.svd(matrix,full_matrices=False)
    rank=int((s>s[0]*1e-8).sum())
    basis=u[:,:rank].contiguous()
    assert torch.allclose(basis.T@basis,torch.eye(rank,device='cuda:0',dtype=torch.float64),atol=1e-8)
    b=torch.tensor(centers,device='cuda:0',dtype=torch.float64)
    w=torch.tensor(weights,device='cuda:0',dtype=torch.float64)
    cluster_table=pd.read_csv(CLUSTERS/'input_tfidf'/name/'cluster_tfidf_ranking.csv')
    selected=cluster_table[cluster_table.cluster.isin(ids)].sort_values('cluster')
    selected.to_csv(folder/'all_input_clusters.csv',index=False)
    capture=read(SCORES/name/'capture_complete.json')
    provenance=dict(model=name,checkpoint_revision=meta['revision'],input_case=capture['case'],
        cluster_ids=ids.tolist(),input_counts=counts[ids].tolist(),matched_occurrences=int(counts.sum()),
        subspace_rank=rank,hidden_size=centers.shape[1],layers=layers,
        cluster_selection='ALL lexical clusters with input_counts > 0; not the single highest TF-IDF cluster.',
        scope='Only lexical items matched by the original dictionary/morphology pipeline. Formatting and unmatched words are not assigned invented cluster IDs.')
    save(folder/'provenance.json',provenance)
    np.savez_compressed(npz_path(folder/'input_cluster_basis.npz'),cluster_ids=ids,counts=counts[ids],
                        centers=centers,orthonormal_span_basis=basis.cpu().numpy(),centroid_weights=weights)
    bins=[];summaries=[];checks=[]
    for entry in sorted(modules,key=lambda x:(x['layer'],x['module'])):
        li=entry['layer'];site=entry['module'];module=f'layer_{li:02d}_{site}'
        source=CLUSTERS/name/module; scores=SCORES/name/module
        stored=npz_path(folder/module/'per_direction_energy_scores.npz')
        if stored.exists():
            with np.load(stored) as z: values={k:z[k].copy() for k in z.files}
        else:
            with np.load(npz_path(source/'coordinates.npz')) as z:
                q=torch.tensor(z['directions'],device='cuda:0',dtype=torch.float64)
                singular=z['singular_values'].astype(float)
            span=(basis.T@q).square().sum(0).cpu().numpy()
            centroid=(w[:,None]*(b@q).square()).sum(0).cpu().numpy()
            with np.load(npz_path(scores/'sorting_scores.npz')) as z:
                absolute=z['fixed_input_gradient_abs_all_positions'].copy()
                signed=z['fixed_input_gradient_signed_all_positions'].copy()
            assert np.allclose(absolute,np.abs(signed),atol=1e-8)
            assert np.all(singular>singular.max()*1e-6)
            keys=read(scores/'metric_axes.json')['keys']
            with np.load(npz_path(scores/'metric_vectors.npz')) as z:
                vectors=z['values']
                raw=vectors[:,keys.index('raw_input_present_mass')].copy()
                stable=vectors[:,keys.index('stable_input_present_mass')].copy()
            values=dict(cluster_span=span,centroid_mean=centroid,absolute=absolute,signed=signed,
                        sigma_neutral=absolute/singular,singular_values=singular,
                        raw_coordinate_share=raw,stable_coordinate_share=stable)
            np.savez_compressed(stored,**values)
            del q,vectors
        d=len(values['cluster_span'])
        trace_error=abs(values['cluster_span'].sum()-rank)
        centroid_error=abs(values['centroid_mean'].sum()-1)
        assert trace_error<.005 and centroid_error<.001,(name,module,trace_error,centroid_error)
        assert np.min(values['cluster_span'])>=0 and np.max(values['cluster_span'])<=1.001
        band=DEPTH[min(2,3*li//layers)][0]
        checks.append(dict(model=name,module=site,layer=li,directions=d,input_clusters=len(ids),span_rank=rank,
                           span_energy_sum=float(values['cluster_span'].sum()),span_trace_error=trace_error,
                           centroid_energy_sum=float(values['centroid_mean'].sum()),centroid_trace_error=centroid_error))
        for order,_ in ORDERS:
            sort=np.argsort(-values[order],kind='stable')
            groups=np.array_split(sort,20)
            for metric,_ in ENERGIES:
                energy=values[metric]
                normal=energy/energy.sum()
                for i,group in enumerate(groups):
                    bins.append(dict(model=name,module=site,layer=li,depth_band=band,order=order,metric=metric,
                        rank_bin=i,rank_percentile=(i+.5)*5,directions_in_bin=len(group),total_directions=d,
                        energy_share=float(normal[group].sum()),mean_direction_energy=float(energy[group].mean()),
                        equal_energy_reference=len(group)/d))
                k5=int(np.ceil(.05*d));k10=int(np.ceil(.1*d))
                summaries.append(dict(model=name,module=site,layer=li,depth_band=band,order=order,metric=metric,
                    top5_energy=float(normal[sort[:k5]].sum()),top10_energy=float(normal[sort[:k10]].sum()),
                    bottom10_energy=float(normal[sort[-k10:]].sum()),
                    top_bottom_ratio=float(normal[sort[:k10]].sum()/normal[sort[-k10:]].sum()),
                    top5_null=k5/d,top10_null=k10/d,
                    score_energy_spearman=float(spearmanr(values[order],energy).statistic)))
            for metric in ['raw_coordinate_share','stable_coordinate_share']:
                for i,group in enumerate(groups):
                    bins.append(dict(model=name,module=site,layer=li,depth_band=band,order=order,metric=metric,
                        rank_bin=i,rank_percentile=(i+.5)*5,directions_in_bin=len(group),total_directions=d,
                        energy_share=None,mean_direction_energy=float(values[metric][group].mean()),equal_energy_reference=None))
        print(name,module,'input-cluster energy and DEU-score rankings complete',flush=True)
        save(out/'status.json',dict(state='running',model=name,module=module))
    pd.DataFrame(bins).to_csv(folder/'rank_bins.csv',index=False)
    pd.DataFrame(summaries).to_csv(folder/'per_layer_summary.csv',index=False)
    pd.DataFrame(checks).to_csv(folder/'checks.csv',index=False)
    del basis,matrix,u,s,b,w
    torch.cuda.empty_cache();gc.collect()


def notes(order):
    definition=dict(ORDERS)[order]
    return [
        f'X in rank curves sorts the SAME fixed-input DEU score from largest to smallest: {definition}. It is NOT singular-value order. Curves have twenty 5%-of-directions bins.',
        'The fixed ARC input selects ALL nine matched lexical clusters in each model. Cluster IDs differ across models; all selected IDs, matched words, counts and checkpoint revisions are saved.',
        'Physical energy uses the squared projection of each unit native DEU direction onto the span of the selected input-cluster centroids, orthonormalized within that span. Up uses V directions; Down uses U directions.',
        'For each layer, energy is normalized across ALL DEUs before binning; the twenty rank bins sum to 100%. Gray is the exact equal-per-direction reference, approximately 5% per bin.',
        'Shallow/middle/deep follow target layer index split into thirds: 0–11/12–23/24–35 for 4B/8B, and 0–13/14–26/27–39 for 14B. Layers are averaged equally within each band.',
        'Raw/stable centroid-inverse coordinate shares are separate non-energy controls. The frequency-weighted centroid control instead averages squared alignment to each selected unit centroid; it is not a disjoint decomposition across clusters.',
        'The score is a first-order correct-option-margin contribution for this one input; it is not a measured ablation effect or a task-wide law. No energy is multiplied by the score or singular value.',
        'Only original cached singular vectors, gradient scores and clusters are reused. No full-model forward/backward pass, clustering, or training is repeated.']


def plot(out):
    all_bins=[];all_summaries=[]
    for name in MODELS:
        if (out/name/'rank_bins.csv').exists():
            all_bins.append(pd.read_csv(out/name/'rank_bins.csv'))
            all_summaries.append(pd.read_csv(out/name/'per_layer_summary.csv'))
    data=pd.concat(all_bins,ignore_index=True); summary=pd.concat(all_summaries,ignore_index=True)
    data.to_csv(out/'all_layer_rank_bins.csv',index=False)
    summary.to_csv(out/'all_layer_summary.csv',index=False)
    group=data.groupby(['model','module','depth_band','order','metric','rank_bin','rank_percentile'],as_index=False).agg(
        energy_share=('energy_share','mean'),mean_direction_energy=('mean_direction_energy','mean'),
        p10=('energy_share',lambda x:x.quantile(.1)),p90=('energy_share',lambda x:x.quantile(.9)),
        reference=('equal_energy_reference','mean'),layers=('layer','nunique'))
    group.to_csv(out/'depth_band_rank_curves.csv',index=False)
    bands=summary.groupby(['model','module','depth_band','order','metric'],as_index=False).agg(
        top5_energy=('top5_energy','mean'),top10_energy=('top10_energy','mean'),bottom10_energy=('bottom10_energy','mean'),
        top_bottom_ratio=('top_bottom_ratio','mean'),mean_spearman=('score_energy_spearman','mean'),layers=('layer','nunique'))
    bands.to_csv(out/'depth_band_summary.csv',index=False)
    for order,_ in ORDERS:
        target=out/order;target.mkdir(exist_ok=True)
        for metric,title in ENERGIES:
            fig,axes=plt.subplots(2,3,figsize=(18,8))
            for col,name in enumerate(MODELS):
                for row,site in enumerate(['up_proj','down_proj']):
                    axis=axes[row,col]
                    d=group[group.model.eq(name)&group.module.eq(site)&group.order.eq(order)&group.metric.eq(metric)]
                    for band,label,color in DEPTH:
                        v=d[d.depth_band.eq(band)].sort_values('rank_percentile')
                        axis.plot(v.rank_percentile,v.energy_share*100,'.-',color=color,label=label)
                        axis.fill_between(v.rank_percentile,v.p10*100,v.p90*100,color=color,alpha=.1)
                    all_values=data[data.model.eq(name)&data.module.eq(site)&data.order.eq(order)&data.metric.eq(metric)].groupby('rank_percentile',as_index=False).energy_share.mean()
                    axis.plot(all_values.rank_percentile,all_values.energy_share*100,'k--',label='All layers: equal-layer mean')
                    ref=d.groupby('rank_percentile').reference.mean()
                    axis.plot(ref.index,ref*100,color='gray',ls=':',label='Equal-direction energy reference')
                    axis.set(title=f'{name} | {site}',xlabel='DEU score-rank percentile (0 = largest score)',ylabel='Input-cluster energy share per 5% rank bin (%)',xlim=(0,100))
                    axis.set_ylim(bottom=0);axis.legend(fontsize=7);axis.grid(alpha=.2)
            finish(fig,target/f'{metric}_by_deu_score_rank.png',notes(order)+[
                'Colored lines compare depth bands; black averages every layer equally. Shading is 10th–90th percentile layer variation, not a confidence interval.'],
                title=f'{title} versus DEU score: shallow, middle, and deep layers')
            fig,axes=plt.subplots(2,3,figsize=(18,8))
            for col,name in enumerate(MODELS):
                for row,site in enumerate(['up_proj','down_proj']):
                    axis=axes[row,col]
                    d=summary[summary.model.eq(name)&summary.module.eq(site)&summary.order.eq(order)&summary.metric.eq(metric)].sort_values('layer')
                    for field,label,color in [('top5_energy','Top-score 5% of DEUs','tab:purple'),('top10_energy','Top-score 10% of DEUs','tab:blue'),('bottom10_energy','Bottom-score 10% of DEUs','tab:orange')]:
                        axis.plot(d.layer,d[field]*100,'.-',label=label,color=color)
                    axis.plot(d.layer,d.top10_null*100,color='gray',ls=':',label='Top/bottom-10% equal-energy reference')
                    axis.set(title=f'{name} | {site}',xlabel='Layer index (0 = first)',ylabel='Input-cluster energy share (%)')
                    axis.set_ylim(bottom=0);axis.legend(fontsize=7);axis.grid(alpha=.2)
            finish(fig,target/f'{metric}_by_layer.png',notes(order)+[
                'Here X is actual model layer, not score rank. Each point sums energy over the independently score-selected top-5%, top-10%, or bottom-10% directions of that layer. No smoothing is applied.'],title=f'{title} in high-score and low-score DEUs across model depth')
        # Sparse depth categories use bars, not lines across arbitrary category indices.
        fig,axes=plt.subplots(2,3,figsize=(18,8))
        for col,name in enumerate(MODELS):
            for row,site in enumerate(['up_proj','down_proj']):
                axis=axes[row,col]
                d=bands[bands.model.eq(name)&bands.module.eq(site)&bands.order.eq(order)&bands.metric.eq('cluster_span')].set_index('depth_band').reindex([b for b,_,_ in DEPTH])
                x=np.arange(3)
                axis.bar(x-.18,d.top10_energy*100,.35,label='Top-score 10%',color='tab:blue')
                axis.bar(x+.18,d.bottom10_energy*100,.35,label='Bottom-score 10%',color='tab:orange')
                axis.axhline(10,color='gray',ls=':',label='Approx. equal-energy reference: 10%')
                axis.set(xticks=x,xticklabels=['Shallow','Middle','Deep'],xlabel='Model depth band',ylabel='Mean input-cluster energy share (%)',title=f'{name} | {site}')
                axis.set_ylim(bottom=0);axis.legend(fontsize=7);axis.grid(axis='y',alpha=.2)
        finish(fig,target/'depth_band_top_vs_bottom_energy.png',notes(order)+[
            'Each bar is the equal-layer mean within its depth band. Bar height compares the top-score and bottom-score 10% of DEUs; it is not a new model evaluation.'],title='Input-cluster subspace energy: top versus bottom DEU scores by model depth')
        fig,axes=plt.subplots(2,3,figsize=(18,8))
        for col,name in enumerate(MODELS):
            for row,site in enumerate(['up_proj','down_proj']):
                axis=axes[row,col]
                for band,label,color in DEPTH:
                    for metric,style,kind in [('raw_coordinate_share','-','raw'),('stable_coordinate_share','--','stable')]:
                        d=group[group.model.eq(name)&group.module.eq(site)&group.order.eq(order)&group.metric.eq(metric)&group.depth_band.eq(band)].sort_values('rank_percentile')
                        axis.plot(d.rank_percentile,d.mean_direction_energy*100,style,marker='.',color=color,label=f'{label}: {kind}')
                axis.set(title=f'{name} | {site}',xlabel='DEU score-rank percentile (0 = largest score)',ylabel='Input-present cluster absolute-coordinate share (%)',xlim=(0,100))
                axis.legend(fontsize=6.5,ncols=2);axis.grid(alpha=.2)
        finish(fig,target/'legacy_coordinate_share_by_deu_score_rank.png',notes(order)+[
            'This control Y is the sum of absolute expansion-coordinate shares in all input-present clusters, averaged within score bins. It is NOT physical energy. Solid = raw inverse; dashed = stable inverse.'],title='Original cluster-coordinate shares, now sorted by DEU score and separated by depth')
    write_report(out,bands)


def write_report(out,bands):
    rows=['# Input-token cluster energy versus DEU score and model depth','',
          'This preliminary experiment answers a different question from SVD-rank aggregation: it sorts native DEUs by the first-order correct-option-margin score for the SAME fixed input, then compares shallow/middle/deep layers. Every lexical cluster present in the input is included, rather than one TF-IDF-selected cluster.','',
          '## Main figures: absolute DEU contribution order','',
          '![Input-cluster energy by DEU score](absolute/cluster_span_by_deu_score_rank.png)','',
          '![High/low-score energy across layers](absolute/cluster_span_by_layer.png)','',
          '![Depth-band bar comparison](absolute/depth_band_top_vs_bottom_energy.png)','',
          '## Energy definition','',
          r'Let $C_x$ contain all original lexical cluster IDs with input counts greater than zero. Their unit centroid columns form $B_x$. An orthonormal basis $Q_x$ spans those columns. For a unit native DEU direction $d_{\ell i}$, define $e_{\ell i}=\|Q_x^T d_{\ell i}\|_2^2$. Its normalized rank-bin energy is $P_{\ell b}=\sum_{i\in R_{\ell b}}e_{\ell i}/\sum_j e_{\ell j}$. All twenty bins sum to one.','',
          'The input has nine matched lexical cluster IDs in each model. Up uses native right singular vectors and Down native left singular vectors, both in hidden space. Every complete layer basis satisfies sum_i e_i approximately rank(Q_x), verified numerically. Because the centroid dictionary is oblique, its inverse-coordinate squares cannot be called physical energy; the new span projection avoids that problem.','',
          r'The centroid control is $\sum_{c\in C_x}w_c(b_c^Td_{\ell i})^2$, with input-occurrence weights summing to one. It also sums to approximately one across all DEUs. Individual centroid overlaps are not disjoint energy components.','',
          'Only words matched by the original lexical dictionary and morphology rules contribute cluster IDs. Stopwords, formatting and unmatched subword strings are not assigned fabricated clusters. Exact selected clusters, representative words, counts and the input are saved per model.','',
          '## Ranking controls','',
          '| Order | Score, largest first | Figures |', '|---|---|---|']
    for key,label in ORDERS:
        rows.append(f'| {key} | {label} | [rank curves]({key}/cluster_span_by_deu_score_rank.png), [layers]({key}/cluster_span_by_layer.png), [depth bars]({key}/depth_band_top_vs_bottom_energy.png), [legacy coordinate control]({key}/legacy_coordinate_share_by_deu_score_rank.png) |')
    rows+=['',
        'Absolute score uses the magnitude of the native first-order margin contribution summed over input positions. Sigma-neutral divides it by the corresponding singular value at fixed original activations and gradients. Signed order places positive contributors before negative ones. No energy is multiplied by those scores or by singular values. The old complete native score arrays are reused, not the cached surrogate from another input.','',
        '## Depth summary: absolute-score order','',
        '| Model | Module | Depth | Layers | Top-score 10% energy | Bottom-score 10% energy | Mean top/bottom ratio |',
        '|---|---|---|---:|---:|---:|---:|']
    selected=bands[bands.order.eq('absolute')&bands.metric.eq('cluster_span')]
    for _,r in selected.sort_values(['model','module','depth_band']).iterrows():
        rows.append(f'| {r.model} | {r.module} | {r.depth_band} | {int(r.layers)} | {r.top10_energy:.2%} | {r.bottom10_energy:.2%} | {r.top_bottom_ratio:.3f} |')
    rows+=['','## Reading guide and raw data','',*['- '+s for s in notes('absolute')],
        '- Means weight layers equally. Shading is 10th–90th percentile layer variation, not a confidence interval. Physical projection-energy rank curves and coordinate-share controls have separate axes and files.',
        '- The fixed input includes the answer choices and Answer: but not the correct answer. The ranking objective uses the known correct option, so this is a labeled sensitivity diagnostic, not an unlabeled deployment rule.', '',
        '[All layer/bin data](all_layer_rank_bins.csv), [per-layer top/bottom summaries](all_layer_summary.csv), [depth-band rank curves](depth_band_rank_curves.csv), [depth-band summary](depth_band_summary.csv). Per-direction energies, raw scores and coefficient controls are retained in central ignored NPZ storage. Original large arrays remain unchanged.']
    (out/'report.md').write_text('\n'.join(rows)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'preliminary/results'/
        (datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S')+'_input_cluster_energy_score_depth_v1'))
    parser.add_argument('--plot_only',action='store_true')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(8)
    if not args.plot_only:
        for name in MODELS:
            process_model(name,args.out)
    plot(args.out)
    save(args.out/'status.json',dict(state='complete',models=MODELS,layer_modules=224,ranking_orders=[k for k,_ in ORDERS]))
    (args.out/'report_complete').touch()
    (ROOT/'preliminary/input_cluster_energy_score_latest.txt').write_text(str(args.out)+'\n')
    print(args.out,flush=True)


if __name__=='__main__':
    main()

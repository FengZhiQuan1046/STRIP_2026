#!/usr/bin/env python3
"""Remove the explicit local singular-value factor from input-dependent DEU ranks."""
import argparse,csv,gc,json,sys
from pathlib import Path
import numpy as np
import torch
from scipy.stats import rankdata
import input_token_direct_projection as original

ROOT=original.ROOT
SOURCE=ROOT/'preliminary/results/20261209_150633_input_token_projection_v1'
OUT=ROOT/'preliminary/results/20261209_202934_input_token_projection_sigma_neutral_v1'
VERSION='explicit_sigma_factor_v1'
EPS=1e-6
plt=original.plt
save=original.save
npz_path=original.npz_path


def write_csv(path,rows):
    if not rows: return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def rho(a,b):
    a=rankdata(a); b=rankdata(b); a-=a.mean(); b-=b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den>1e-20 else None


def partial_rho(a,b,s):
    z=rankdata(s); z-=z.mean(); z/=max(np.linalg.norm(z),1e-20)
    a=rankdata(a); a-=a.mean(); a-=z*(z@a)
    b=rankdata(b); b-=b.mean(); b-=z*(z@b)
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den>1e-20 else None


def comparison_figure(path,name,layer,site,source,family,native,neutral,features,vocab,fixed):
    fig,axes=plt.subplots(2,2,figsize=(15,9)); x=(np.arange(20)+.5)*5
    for col,(title,score) in enumerate([('Original score: |c_i|',native),('Explicit sigma factor removed: |c_i| / sigma_i',neutral)]):
        order=np.argsort(-score,kind='stable'); vb=original.bin_sum(vocab['unit'],order)
        for key,label,color in [('all','All input positions','tab:blue'),('unique','Unique input token IDs','tab:purple'),('key','TF-IDF keyword pieces','tab:orange')]:
            energy=original.bin_sum(features[key+'_energy'][fixed],order)
            axes[0,col].plot(x,energy,marker='.',color=color,label=label)
            axes[1,col].plot(x,energy/vb,marker='.',color=color,label=label)
        axes[0,col].plot(x,vb,'k--',label='Whole-vocabulary reference')
        axes[0,col].axhline(.05,color='gray',ls=':',label='Equal-energy reference: 0.05')
        axes[1,col].axhline(1,color='gray',ls=':',label='Vocabulary-normalized reference: 1')
        for row in range(2):
            a=axes[row,col]; a.set_xlim(0,100); a.set_xlabel('Score-rank percentile (0 = largest score magnitude)'); a.legend(fontsize=8,ncols=2)
            a.set_ylabel('Energy share in each 5%-of-directions bin' if row==0 else 'Input-bin energy / vocabulary-bin energy')
            a.set_title(title if row==0 else 'Same ordering; whole-vocabulary geometry controlled')
    fig.suptitle(f'{name} | layer {layer} | {site} | {source} | {family}',fontsize=13)
    original.add_reading_guide(fig,[
        'Fixed input: Which body system protects the brain from getting bumped? Full options, input tokens and keyword weights are saved in inputs.json.',
        'Left sorts by the original contribution magnitude. Right sorts by that SAME contribution divided by its singular value; neither score is signed.',
        'Every curve uses identical squared projections of unit token vectors onto unit SVD directions. Only direction ordering changes between columns.',
        'Top: each point sums one 5% rank bin, and all 20 bins sum to about one. Blue = all positions; purple = unique IDs; orange = independently selected keywords.',
        'Black dashed = every non-special vocabulary token averaged equally. Bottom divides input-bin energy by that same vocabulary-bin energy; gray 1 = equal concentration.',
        'For gradient ranks, c_i sums native first-order correct-margin contributions over input positions. For direct-logit ranks, c_i is the final-position local Down SCA.',
        'Dividing by sigma removes the explicit LOCAL factor at fixed native activations and gradients. It does not rerun a spectrally flattened model or remove implicit dependence.',
        'A persistent tail peak cannot be attributed solely to multiplying this score by sigma. It may still reflect direction geometry, score selection or the chosen input.'
    ])
    fig.savefig(path,dpi=150); plt.close(fig)


def weighting_figure(path,name,layer,site,source,s,features,vocab,fixed):
    fig,axes=plt.subplots(1,2,figsize=(15,5)); x=(np.arange(20)+.5)*5; order=np.argsort(-s,kind='stable'); scale=(s/s.max())**2
    for a,key,title in zip(axes,['all_energy','key_energy'],['All input positions','TF-IDF keyword pieces']):
        for vec,label,color in [(features[key][fixed],'Input tokens','tab:blue'),(vocab['unit'],'Whole vocabulary','black')]:
            weighted=vec*scale; weighted/=weighted.sum()
            a.plot(x,original.bin_sum(vec,order),color=color,marker='.',label=label+': unit directions only')
            a.plot(x,original.bin_sum(weighted,order),color=color,ls='--',label=label+': artificial sigma-squared weighting')
        a.axhline(.05,color='gray',ls=':'); a.set(title=title,xlabel='Singular-value rank percentile (0 = largest)',ylabel='Normalized energy share per 5% rank bin'); a.legend(fontsize=7)
    fig.suptitle(f'{name} | layer {layer} | {site} | {source}: projection-magnitude audit')
    original.add_reading_guide(fig,[
        'Solid lines are exactly the original experiment: squared cosine projections with NO singular-value multiplication. Their numerical values are unchanged.',
        'Dashed lines deliberately add sigma_i squared, then renormalize across directions. This diagnostic is not the old measurement or an actual contextual forward pass.',
        'Both use the same singular-value ordering so the difference isolates explicit projection weighting. Blue = fixed input; black = all vocabulary token IDs.',
        'All 20 bins sum to one for each curve. A tail peak in the solid curve is therefore not produced by multiplying its projection by a singular value.',
        'This audit retains singular-value rank only as a reference; the separate ranking-ablation figure removes sigma from the contribution-based ordering.'
    ])
    fig.savefig(path,dpi=150); plt.close(fig)


@torch.inference_mode()
def run_module(name,path,source,docs,fixed,device):
    layer=int(path.name.split('_')[1]); site='_'.join(path.name.split('_')[2:])
    target=OUT/name/path.name/source; target.mkdir(parents=True,exist_ok=True)
    if (target/'complete.json').exists() and original.read(target/'complete.json').get('version')==VERSION: return
    prior=SOURCE/name/path.name/source
    raw_path=npz_path(prior/'raw_direct_projection.npz')
    with np.load(raw_path) as z:
        s=z['singular_values'].astype(np.float64)
        features={k:z[k] for k in ['all_energy','unique_energy','key_energy','bpe_key_energy','centered_all_energy','centered_key_energy','raw_all_rms','raw_key_rms','all_enrichment','unique_enrichment','key_enrichment','bpe_key_enrichment','centered_key_enrichment']}
        vocab={k:z['vocabulary_'+k] for k in ['raw','unit','centered_unit']}
        raw=z['raw_projections']; token_ids=z['token_ids']; norms=z['token_norms']; unit=raw/norms[:,None]
    if not np.all(s>s.max()*EPS): raise RuntimeError('A numerically unresolved singular value requires an explicit retained-subspace protocol')
    with np.load(npz_path(path/'coordinates.npz')) as z: q=torch.tensor(z['directions'],device=device)
    scores,definitions,audit=original.native_scores.native_input_orders(name,layer,site,q,torch.tensor(s,device=device,dtype=torch.float32),device)
    sampling_json=original.read(SOURCE/name/source/'sampling.json')
    assert sampling_json['union_token_ids']==token_ids.tolist()
    index={int(t):i for i,t in enumerate(token_ids)}
    sampling={'union':token_ids,'index':index}
    null_weights=np.zeros((len(sampling_json['random_sets']),len(token_ids)),np.float32)
    for j,group in enumerate(sampling_json['random_sets']):
        for token,w in zip(group,sampling_json['key_token_weights']): null_weights[j,index[token]]+=w
    null=(torch.tensor(null_weights,device=device)@torch.tensor(unit,device=device).square()).cpu().numpy()
    families=[('native_gradient_all_positions','fixed_input_gradient_abs_all_positions')]
    if site=='down_proj': families.append(('direct_logit_sca','fixed_input_down_direct_sca_abs'))
    results=[]; sensitivity=[]; curve_rows=[]; data={'singular_values':s}
    for family,key in families:
        native=scores[key].astype(np.float64); neutral=native/s
        data[family+'_original_score']=native; data[family+'_sigma_neutral_score']=neutral
        comparison_figure(target/(family+'_ranking_ablation.png'),name,layer,site,source,family,native,neutral,features,vocab,fixed)
        for mode,score in [('original',native),('sigma_neutral',neutral)]:
            order=np.argsort(-score,kind='stable'); data[family+'_'+mode+'_order']=order
            stats=original.statistics(features,score,docs,device,[fixed]); group=target/(family+'_'+mode); group.mkdir(exist_ok=True)
            write_csv(group/'statistics.csv',stats)
            if mode=='sigma_neutral':
                definition='abs(native contribution) / singular value, descending; explicit local sigma factor removed at fixed native activations/gradients.'
                original.draw(group,name,source,layer,site,family+'_'+mode,definition,score,features,vocab,raw,unit,null,sampling,docs,fixed)
            vb=original.bin_sum(vocab['unit'],order); ce=original.bin_sum(vocab['centered_unit'],order)
            curves={k:original.bin_sum(features[k][fixed],order) for k in ['all_energy','unique_energy','key_energy','bpe_key_energy']}
            curves.update(vocabulary_energy=vb,all_enrichment=curves['all_energy']/vb,key_enrichment=curves['key_energy']/vb,
                centered_key_enrichment=original.bin_sum(features['centered_key_energy'][fixed],order)/ce)
            bins=[dict(rank_percentile=(i+.5)*5,**{k:float(v[i]) for k,v in curves.items()}) for i in range(20)]
            write_csv(group/'fixed_input_bins.csv',bins)
            curve_rows += [dict(family=family,mode=mode,**row) for row in bins]
            for r in stats:
                results.append(dict(model=name,layer=layer,module=site,source=source,family=family,mode=mode,metric=r['metric'],
                    rho=r['rho'],partial_rho_controlling_sigma=partial_rho(score,features[r['metric']][fixed],s),
                    score_sigma_rho=rho(score,s),head_tail_ratio=r['head_tail_ratio'],head10_total_energy=r['head10_total_energy'],
                    p_block_shuffle=r['p_block_shuffle'],q_within_group=r['q_within_group']))
        for cutoff in [1e-6,1e-4,1e-3,1e-2]:
            keep=s>s.max()*cutoff
            sensitivity.append(dict(family=family,relative_sigma_cutoff=cutoff,retained=int(keep.sum()),excluded=int((~keep).sum()),
                neutral_score_key_energy_rho=rho(neutral[keep],features['key_energy'][fixed,keep]),
                neutral_score_key_enrichment_rho=rho(neutral[keep],features['key_enrichment'][fixed,keep])))
    weighting_figure(target/'coefficient_weighting_control.png',name,layer,site,source,s,features,vocab,fixed)
    np.savez_compressed(npz_path(target/'ranking_scores.npz'),**data)
    write_csv(target/'comparison_statistics.csv',results); write_csv(target/'all_fixed_input_bins.csv',curve_rows); write_csv(target/'inverse_sigma_sensitivity.csv',sensitivity)
    save(target/'provenance.json',dict(source_raw_npz=str(raw_path.relative_to(ROOT)),source_directions_npz=str(npz_path(path/'coordinates.npz').relative_to(ROOT)),
        source_capture=str(npz_path(original.native_scores.OUT/name/'capture'/f'{layer:02d}_{site}.npz').relative_to(ROOT)),
        projection='UNCHANGED unit-token dot unit-direction, squared; do not divide this by sigma',
        ranking='Original magnitude / sigma; conditional local first-order equal-singular-value diagnostic, not a new model forward pass',
        minimum_relative_singular_value=float(s.min()/s.max()),excluded_main_directions=0,native_contraction_error=audit,case_id=docs[fixed]['id']))
    save(target/'complete.json',dict(version=VERSION,model=name,layer=layer,module=site,source=source,families=[f for f,k in families],statistics=results))
    del q,raw,unit,features; gc.collect(); torch.cuda.empty_cache()
    print(name,layer,site,source,'complete',flush=True)


def summaries():
    return [original.read(p) for p in sorted(OUT.glob('Qwen3-*/layer_*_proj/*/complete.json'))]


def overview(name,items):
    selected=[r for r in items if r['model']==name and r['source']=='input_embedding']
    if not selected: return
    fig,axes=plt.subplots(2,2,figsize=(15,8)); x=(np.arange(20)+.5)*5
    for col,site in enumerate(['up_proj','down_proj']):
        rows=[r for r in selected if r['module']==site]
        for mode,color in [('original','tab:blue'),('sigma_neutral','tab:orange')]:
            curves=[]
            for r in rows:
                p=OUT/name/f"layer_{r['layer']:02d}_{site}"/'input_embedding'/('native_gradient_all_positions_'+mode)/'fixed_input_bins.csv'
                curves.append(np.genfromtxt(p,delimiter=',',names=True))
            if not curves: continue
            for row,metric in enumerate(['key_energy','key_enrichment']):
                y=np.array([c[metric] for c in curves]); lo,hi=np.quantile(y,[.1,.9],axis=0)
                a=axes[row,col]; a.plot(x,y.mean(0),color=color,marker='.',label=f'{mode}: mean of {len(curves)} layers'); a.fill_between(x,lo,hi,color=color,alpha=.15)
        for row in range(2):
            a=axes[row,col]; a.axhline(.05 if row==0 else 1,color='gray',ls=':'); a.set(title=site,xlabel='Score-rank percentile (0 = largest magnitude)',ylabel='Keyword energy per 5% rank bin' if row==0 else 'Keyword-bin / vocabulary-bin energy',xlim=(0,100))
            if a.get_legend_handles_labels()[0]: a.legend(fontsize=8)
    fig.suptitle(name+': original versus sigma-neutral gradient ranking')
    original.add_reading_guide(fig,[
        'Blue sorts by original absolute first-order gradient contribution. Orange divides that score by sigma before sorting. Both use the same fixed ARC input.',
        'Top measures unit-keyword-vector projection energy per rank bin; no curve multiplies projection coefficients by sigma. Twenty bins sum to about one.',
        'Bottom divides each layer bin by its vocabulary reference before averaging. Gray 1 = equal concentration relative to the vocabulary.',
        'Lines average all completed layers equally. Shading is the 10th-90th percentile across layers, not statistical uncertainty; Up and Down are separate columns.',
        'Keyword selection is unchanged text-only TF-IDF. Removing the explicit local factor does not erase indirect dependence of native activations/gradients on model weights.'
    ])
    fig.savefig(OUT/name/'ranking_ablation_overview.png',dpi=150); plt.close(fig)


def report(make_overviews=False):
    OUT.mkdir(parents=True,exist_ok=True); items=summaries(); rows=[row for item in items for row in item['statistics']]
    state=original.read(OUT/'status.json') if (OUT/'status.json').exists() else {'state':'queued'}
    lines=['# Input-token projection with the explicit singular-value factor removed','',f'Run status: `{state}`. Completed layer/module/source groups: {len(items)}.','',
        '## What is and is not removed','',
        'The original projection already used unit singular vectors without singular-value multiplication. Its energy values are reused exactly. Dividing those energy values by sigma squared would introduce inverse weighting rather than remove an existing factor. This experiment instead removes the explicit sigma factor in the INPUT-DEPENDENT RANKING SCORE.','',
        r'For $W=\sum_i\sigma_i u_i v_i^T$, fixed native module input $h_t$ and output gradient $g_t$, the first-order component score is',
        r'$$c_i=\sigma_i\sum_t (u_i^Tg_t)(v_i^Th_t),\qquad r_i^{\mathrm{original}}=|c_i|,\qquad r_i^{\mathrm{neutral}}=|c_i|/\sigma_i.$$','',
        'For Down direct-logit SCA, replace the gradient with the target-token LM-head vector and use the last prompt position. Up uses the cached input-side V basis; Down uses the output-side U basis. The cached factors contain one explicit sigma, which is removed once, not twice.','',
        r'The plotted token energy remains $E_i(x)=\sum_t w_t(\hat e_t^Tq_i)^2$, with $\sum_iE_i\approx1$. Only the ranking changes between the original and neutral comparison panels.','',
        '**Scope:** this is a conditional local first-order equal-singular-value diagnostic at fixed original-model activations/gradients. It is not a forward/backward pass through a spectrally flattened network. Native activations, gradients, singular-vector geometry and correlations with sigma can retain indirect dependence. Neutral ranks need not be statistically independent of singular values. Partial Spearman correlations controlling singular-value rank are provided as a descriptive sensitivity analysis, not causal adjustment.','',
        '## Protocol and outputs','',
        '- Qwen3-4B, 8B and official 14B (the prior proxy for requested 13B), all layers, Up and Down. Run on physical GPU1 in a separate tmux session. No clustering or retraining. Reuse the existing exact-basis raw arrays and gradient capture.','- Identical fixed ARC brain-protection input and original TF-IDF keyword selection; full input metadata is copied per model. This rerun isolates score normalization for that input; it does not newly collect per-input gradients for all 128 prompts.','- Input embeddings are primary for both modules; untied LM-head vectors are a separate Down sensitivity control. The original matrices and SVD axes remain unchanged.','- Scores are divided by sigma in float64 after exact-basis native score calculation. Require sigma / max(sigma) > 1e-6 for every main direction, otherwise stop rather than silently clamp. Additional cutoffs 1e-4, 1e-3 and 1e-2 are reported separately.','- `*_ranking_ablation.png`: original versus neutral ordering, identical energy values, with input/vocabulary enrichment below. `coefficient_weighting_control.png`: original unit-direction projection versus deliberately sigma-squared-weighted projection, both on singular-value rank. Dashed weighted curves are artificial diagnostics, not the original measurement.','- Each neutral ranking directory contains the detailed six-panel plot, individual keyword curves, binned CSV and per-metric statistics. Small score/order arrays are saved centrally in ignored NPZ storage; large raw projections are referenced through provenance rather than duplicated.','- Spearman rho, head/tail ratios, score/sigma associations and partial rank correlations are descriptive. Permutation p-values and within-group BH follow the previous implementation; comparisons across layers/models are not independent and do not establish pruning safety.','','## Live comparisons','']
    aggregate=[]
    for name in original.MODELS:
        current=[i for i in items if i['model']==name]
        if make_overviews: overview(name,items)
        lines += [f'### {name}','',f'Completed groups: {len(current)}.','']
        if (OUT/name/'ranking_ablation_overview.png').exists(): lines += [f'[Across-layer comparison]({name}/ranking_ablation_overview.png)','']
        for site in ['up_proj','down_proj']:
            for mode in ['original','sigma_neutral']:
                r=[v for v in rows if v['model']==name and v['module']==site and v['source']=='input_embedding' and v['family']=='native_gradient_all_positions' and v['mode']==mode and v['metric']=='key_enrichment']
                if r:
                    med=float(np.median([v['rho'] for v in r])); frac=float(np.mean([v['rho']>0 for v in r])); aggregate.append(dict(model=name,module=site,mode=mode,completed_layers=len(r),median_keyword_enrichment_rho=med,positive_layer_fraction=frac))
                    lines.append(f'- {site}, {mode}: median keyword-enrichment rho **{med:.4f}**; positive in **{sum(v["rho"]>0 for v in r)}/{len(r)}** completed layers.')
        lines += ['', '| Layer | Module | Vector source | Gradient rank comparison | Direct-logit rank comparison | Projection-weight audit |','|---|---|---|---|---|---|']
        for r in current:
            prefix=f"{name}/layer_{r['layer']:02d}_{r['module']}/{r['source']}"
            sca=f'[comparison]({prefix}/direct_logit_sca_ranking_ablation.png)' if r['module']=='down_proj' else 'Not defined for Up'
            lines.append(f"| {r['layer']} | {r['module']} | {r['source']} | [comparison]({prefix}/native_gradient_all_positions_ranking_ablation.png) | {sca} | [audit]({prefix}/coefficient_weighting_control.png) |")
        lines+=['']
    if rows:
        write_csv(OUT/'all_comparison_statistics.csv',rows); write_csv(OUT/'cross_layer_summary.csv',aggregate)
        lines += ['Positive rho means high ranking scores align with larger token energy or enrichment; near-zero or negative results are retained. Removing the explicit factor alone does not require a decreasing curve. [All statistics](all_comparison_statistics.csv) and [cross-layer summaries](cross_layer_summary.csv).','']
    (OUT/'report.md').write_text('\n'.join(lines))


def run(name,device,module=None):
    out=OUT/name; out.mkdir(parents=True,exist_ok=True)
    inputs=original.read(SOURCE/name/'inputs.json'); save(out/'inputs.json',inputs); docs=inputs['documents']; fixed=inputs['fixed_index']
    paths=sorted((original.BASE/name).glob('layer_*_proj')); paths.sort(key=lambda p:(p.name!='layer_27_down_proj',p.name))
    if module: paths=[p for p in paths if p.name==module]
    if not paths: raise ValueError('No matching modules')
    for path in paths:
        sources=['input_embedding']
        if (SOURCE/name/path.name/'lm_head').is_dir(): sources.append('lm_head')
        for source in sources:
            save(OUT/'status.json',dict(state='running',model=name,module=path.name,source=source,version=VERSION))
            run_module(name,path,source,docs,fixed,device); report()
    report(make_overviews=True)


def self_test():
    rng=np.random.default_rng(31); h=rng.normal(size=(7,11)); g=rng.normal(size=(7,11)); s=np.geomspace(10,.01,11)
    a=h; b=g*s; original_score=abs((a*b).sum(0)); neutral=original_score/s; expected=abs((h*g).sum(0))
    assert np.allclose(neutral,expected)
    a=h*s; b=g; assert np.allclose(abs((a*b).sum(0))/s,expected)
    altered=s*rng.uniform(.1,3,size=len(s)); assert np.allclose(abs((h*(g*altered)).sum(0))/altered,expected)
    assert np.allclose(abs((h*(g*altered)).sum(0)),altered*expected)
    print('Up/Down explicit-factor removal and per-direction spectrum-perturbation invariance passed',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,default=OUT); parser.add_argument('--model',choices=original.MODELS); parser.add_argument('--module'); parser.add_argument('--self-test',action='store_true'); parser.add_argument('--report',action='store_true'); args=parser.parse_args()
    OUT=args.out; OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32=False
    if args.self_test: self_test()
    elif args.report: report(make_overviews=True)
    else:
        for name in ([args.model] if args.model else original.MODELS): run(name,torch.device('cuda'),args.module)
        save(OUT/'status.json',dict(state='complete',version=VERSION)); report(make_overviews=True); (OUT/'report_complete').touch()

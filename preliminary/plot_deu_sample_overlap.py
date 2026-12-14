#!/usr/bin/env python3
"""Same-dataset, different-input overlap of high-scoring DEUs in a shared cached basis."""
import argparse,gc,hashlib,json,math,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import hypergeom
import input_token_direct_projection as base

ROOT=base.ROOT
SOURCE=ROOT/'preliminary/results/20261207_033628_reasoning_deu_circuits_up_down'
OUT=ROOT/'preliminary/results/20261210_013135_deu_sample_overlap_v1'
FRACTIONS=(.01,.02,.05,.10,.20)
MODES=('sigma_neutral','original')
TASKS=list(base.TASKS)


def stable_seed(text): return int(hashlib.sha256(text.encode()).hexdigest()[:8],16)


def random_jaccard(d,k):
    x=np.arange(max(0,2*k-d),k+1)
    return float(np.sum(hypergeom.pmf(x,d,k,k)*x/(2*k-x)))


def finite_mean(x):
    x=np.asarray(x); x=x[np.isfinite(x)]
    return float(x.mean()) if len(x) else None


def render_matrix(a,matrix,xlabels,ylabels,percent=True):
    im=a.imshow(matrix*100 if percent else matrix,vmin=0,vmax=100 if percent else 1,cmap='viridis',aspect='auto')
    a.set_xticks(range(len(xlabels)),xlabels,rotation=30,ha='right',fontsize=8)
    a.set_yticks(range(len(ylabels)),ylabels,fontsize=8)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value=matrix[i,j]
            if np.isfinite(value): a.text(j,i,f'{100*value:.1f}' if percent else f'{value:.2f}',ha='center',va='center',fontsize=7,color='black' if value>.55 else 'white')
    return im


@torch.inference_mode()
def run(model,device):
    out=OUT/model; out.mkdir(parents=True,exist_ok=True)
    cases=[c for c in base.read(SOURCE/model/'cases.json') if c['split']=='fit']
    assert len(cases)==96 and len(set(c['id'] for c in cases))==96
    task_ids={task:np.array([i for i,c in enumerate(cases) if c['task']==task]) for task in TASKS}
    assert all(len(ids)==12 for ids in task_ids.values())
    base.save(out/'samples.json',dict(source=str((SOURCE/model/'cases.json').relative_to(ROOT)),split='fit/calibration',cases=cases,
        dataset_sample_indices={task:ids.tolist() for task,ids in task_ids.items()}))
    inventory=base.read(SOURCE/model/'inventory.json')
    pair_totals={}; pair_counts={}; task_matrices={}; within_rows=[]; group_rows=[]
    for module_index,entry in enumerate(inventory):
        layer=entry['layer']; site=entry['module']; name=f'layer_{layer:02d}_{site}'
        original_path=base.npz_path(SOURCE/model/'screen'/f'{layer:02d}_{site}.npz')
        with np.load(original_path) as z: proxy=z['margin_proxy'].astype(np.float64); singular=z['singular_values'].astype(np.float64)
        assert proxy.shape[0]==96 and np.isfinite(proxy).all() and np.isfinite(singular).all()
        eligible=singular>singular.max()*1e-6; ids=np.flatnonzero(eligible); d=len(ids)
        assert d>1
        raw=abs(proxy[:,eligible]); supported=(raw.max(1)>0)
        permutations=np.stack([np.random.default_rng(stable_seed(f'{model}:{name}:{c["id"]}')).permutation(d) for c in cases])
        permutations=torch.tensor(permutations,device=device); columns=torch.tensor(ids,device=device)
        payload={'eligible_direction_ids':ids,'singular_values':singular,'supported_samples':supported}
        diagnostics={}
        for mode in MODES:
            score=raw/singular[eligible][None,:] if mode=='sigma_neutral' else raw
            values=torch.tensor(score,device=device)
            permuted=values.gather(1,permutations); rank=torch.argsort(permuted,dim=1,descending=True,stable=True)
            order=permutations.gather(1,rank)
            for fraction in FRACTIONS:
                k=max(1,math.ceil(d*fraction)); chance=k/d; expected_jaccard=random_jaccard(d,k)
                chosen=order[:,:k]
                mask=torch.zeros((96,d),device=device); mask.scatter_(1,chosen,1)
                counts=(mask@mask.T).cpu().numpy().astype(np.int32)
                overlap=counts.astype(float)/k; valid=supported[:,None]&supported[None,:]
                overlap[~valid]=np.nan
                jac=counts.astype(float)/(2*k-counts); jac[~valid]=np.nan
                corrected=(overlap-chance)/(1-chance)
                key=f'{mode}_{int(fraction*100):02d}'
                chosen_ids=columns[chosen].cpu().numpy(); chosen_ids[~supported]=-1
                payload[key+'_selected_ids']=chosen_ids.astype(np.int32)
                payload[key+'_pair_intersections']=counts.astype(np.uint16)
                threshold=values.gather(1,chosen[:,-1:]).cpu().numpy().ravel()
                tied=(score==threshold[:,None]).sum(1)
                diagnostics[key]=dict(k=k,universe=d,random_expected_overlap=chance,random_expected_jaccard=expected_jaccard,
                    boundary_tied_samples=int(((tied>1)&supported).sum()),unsupported_samples=int((~supported).sum()))
                acc_key=(mode,fraction,site)
                if acc_key not in pair_totals:
                    pair_totals[acc_key]=np.zeros((96,96)); pair_counts[acc_key]=np.zeros((96,96),np.int32)
                    task_matrices[acc_key]=[]
                pair_totals[acc_key]+=np.nan_to_num(overlap,nan=0); pair_counts[acc_key]+=np.isfinite(overlap)
                task_matrix=np.zeros((8,8))
                for task_index,task in enumerate(TASKS):
                    rows=task_ids[task]; block=overlap[np.ix_(rows,rows)]; upper=np.triu_indices(len(rows),1)
                    within=block[upper]; local_jac=jac[np.ix_(rows,rows)][upper]; local_corrected=corrected[np.ix_(rows,rows)][upper]
                    outside=np.array([i for i,c in enumerate(cases) if c['task']!=task]); cross=overlap[np.ix_(rows,outside)].ravel()
                    responses=[cases[i]['response'].strip() for i in rows]
                    same=np.array([responses[a]==responses[b] for a,b in zip(*upper)])
                    local_mask=mask[torch.tensor(rows,device=device)].sum(0).cpu().numpy()
                    pair_records=[]
                    for a,b in zip(*upper):
                        value=block[a,b]
                        if np.isfinite(value): pair_records.append(value)
                    within_rows.append(dict(model=model,layer=layer,module=site,mode=mode,top_fraction=fraction,task=task,samples=12,supported_samples=int(supported[rows].sum()),
                        pairs=len(pair_records),k=k,universe=d,mean_overlap=finite_mean(within),median_overlap=float(np.nanmedian(within)) if np.isfinite(within).any() else None,
                        mean_jaccard=finite_mean(local_jac),chance_overlap=chance,chance_jaccard=expected_jaccard,mean_chance_corrected_overlap=finite_mean(local_corrected),
                        mean_cross_dataset_overlap=finite_mean(cross),within_minus_cross=finite_mean(within)-finite_mean(cross) if np.isfinite(within).any() and np.isfinite(cross).any() else None,
                        same_answer_label_overlap=finite_mean(within[same]),different_answer_label_overlap=finite_mean(within[~same]),same_answer_pairs=int(np.isfinite(within[same]).sum()),
                        different_answer_pairs=int(np.isfinite(within[~same]).sum()),union_size=int((local_mask>0).sum()),intersection_all_samples=int((local_mask==12).sum()),
                        selected_in_at_least_9_samples=int((local_mask>=9).sum()),boundary_tied_samples=int(((tied[rows]>1)&supported[rows]).sum())))
                    for other_index,other in enumerate(TASKS):
                        if task==other: value=finite_mean(within)
                        else: value=finite_mean(overlap[np.ix_(rows,task_ids[other])])
                        task_matrix[task_index,other_index]=value if value is not None else np.nan
                task_matrices[acc_key].append(task_matrix)
                group_rows.append(dict(model=model,layer=layer,module=site,mode=mode,top_fraction=fraction,k=k,universe=d,excluded_directions=int((~eligible).sum()),unsupported_samples=int((~supported).sum())))
            del values,permuted,rank,order,mask
        target=out/name; target.mkdir(exist_ok=True)
        np.savez_compressed(base.npz_path(target/'selected_sets_and_pair_counts.npz'),**payload)
        base.save(target/'definitions.json',dict(source_npz=str(original_path.relative_to(ROOT)),cached_basis_reconstruction_error=entry['reconstruction_error'],
            score='abs(0.5 * (context-mean detector * context-mean gradient-effector + final-position detector * final-position gradient-effector))',
            normalization='sigma_neutral divides the above absolute proxy by the cached singular value; original leaves its explicit sigma factor intact',
            tie_policy='Independent deterministic per-input permutations break exact score ties before stable sorting; zero-score inputs are unsupported',diagnostics=diagnostics))
        base.save(OUT/'status.json',dict(state='computing',model=model,module=name,completed_modules=module_index+1,total_modules=len(inventory)))
        print(model,name,'overlap complete',flush=True); gc.collect()
    pd.DataFrame(within_rows).to_csv(out/'per_layer_dataset_overlap.csv',index=False)
    pd.DataFrame(group_rows).to_csv(out/'module_diagnostics.csv',index=False)
    for (mode,fraction,site),sums in pair_totals.items():
        counts=pair_counts[mode,fraction,site]; means=np.divide(sums,counts,out=np.full_like(sums,np.nan),where=counts>0)
        matrices=np.stack(task_matrices[mode,fraction,site]); target=out/mode; target.mkdir(exist_ok=True)
        np.savez_compressed(base.npz_path(target/f'{site}_top{int(fraction*100):02d}_aggregated.npz'),sample_overlap_mean=means,
            sample_overlap_module_counts=counts,dataset_overlap_mean=np.nanmean(matrices,axis=0),dataset_order=np.array(TASKS))
    base.save(out/'status.json',dict(state='complete',modules=len(inventory),calibration_samples=96)); generate()


def load_aggregated(model,mode,site,fraction=.05):
    path=base.npz_path(OUT/model/mode/f'{site}_top{int(fraction*100):02d}_aggregated.npz')
    with np.load(path) as z: return {k:z[k].copy() for k in z.files}


def generate():
    models=[m for m in base.MODELS if (OUT/m/'per_layer_dataset_overlap.csv').exists()]
    if not models: return
    df=pd.concat([pd.read_csv(OUT/m/'per_layer_dataset_overlap.csv') for m in models],ignore_index=True)
    df.to_csv(OUT/'all_per_layer_dataset_overlap.csv',index=False)
    summary=df.groupby(['model','module','mode','top_fraction','task'],as_index=False).agg(layers=('layer','nunique'),mean_overlap=('mean_overlap','mean'),
        mean_jaccard=('mean_jaccard','mean'),chance_overlap=('chance_overlap','mean'),mean_chance_corrected_overlap=('mean_chance_corrected_overlap','mean'),
        mean_cross_dataset_overlap=('mean_cross_dataset_overlap','mean'),within_minus_cross=('within_minus_cross','mean'),
        same_answer_label_overlap=('same_answer_label_overlap','mean'),different_answer_label_overlap=('different_answer_label_overlap','mean'))
    summary.to_csv(OUT/'dataset_overlap_summary.csv',index=False)
    for mode in MODES:
        target=OUT/mode; target.mkdir(exist_ok=True)
        fig,axes=base.plt.subplots(1,2,figsize=(18,5))
        for col,site in enumerate(['up_proj','down_proj']):
            t=summary[summary['mode'].eq(mode)&summary.module.eq(site)&summary.top_fraction.eq(.05)]
            matrix=t.pivot(index='model',columns='task',values='mean_overlap').reindex(index=list(base.MODELS),columns=TASKS).values
            im=render_matrix(axes[col],matrix,TASKS,list(base.MODELS)); axes[col].set(title=site,xlabel='Dataset: pairs are different samples of this dataset',ylabel='Model')
        fig.colorbar(im,ax=axes.ravel().tolist(),label='Mean shared fraction of selected top-5% DEUs (%)',shrink=.85)
        fig.suptitle('Same-dataset high-score DEU overlap across different inputs | '+mode)
        base.add_reading_guide(fig,[
            'Each cell averages the 66 distinct input pairs among twelve retained calibration samples, then averages layers equally within the specified Up/Down projection.',
            'For each sample and layer/module, select k = ceil(0.05 * eligible directions). Overlap = |top-k(A) intersect top-k(B)| / k; 100% means identical selected sets.',
            'Random independent sets of this size share about 5%, not 0%. Singular values below 1e-6 of the maximum are excluded from the universe; exact values are saved.',
            'Primary sigma_neutral uses absolute cached margin-gradient proxy divided by sigma. Original is the same cached proxy without division. Both ranks vary with input.',
            'These are prior calibration inputs and a shared cached basis per module, not fresh held-out data or the newer exact all-position native-gradient capture.',
            'Direction IDs are compared only within the same layer/module/model. High overlap can reflect shared task, prompt format, answer labels or general computations.'
        ])
        fig.savefig(target/'same_dataset_overlap_overview.png',dpi=160); base.plt.close(fig)
        fig,axes=base.plt.subplots(2,3,figsize=(18,11))
        for col,model in enumerate(base.MODELS):
            for row,site in enumerate(['up_proj','down_proj']):
                a=axes[row,col]
                if model not in models: a.set_title(model+' pending'); continue
                matrix=load_aggregated(model,mode,site)['dataset_overlap_mean']; im=render_matrix(a,matrix,TASKS,TASKS)
                a.set(title=f'{model} | {site}',xlabel='Dataset of second input',ylabel='Dataset of first input')
        fig.colorbar(im,ax=axes.ravel().tolist(),label='Mean top-5% set overlap (%)',shrink=.85)
        fig.suptitle('Within-dataset versus between-dataset high-score DEU overlap | '+mode)
        base.add_reading_guide(fig,[
            'Diagonal cells average distinct sample pairs WITHIN a dataset (66 pairs), not self-pairs. Off-diagonal cells average all 12x12 pairs from different datasets.',
            'Overlap is shared DEUs divided by selected set size k; k is the highest-scoring 5% of eligible directions in each layer/module. Random reference is about 5%.',
            'Each matrix averages layers equally. Top = Up; bottom = Down; columns = models. All panels use the same 0-100% color scale; cell numbers are percentages.',
            'If diagonal and off-diagonal values are similarly high, overlap alone does not establish task-specific circuits. Differences can also reflect format and correct-answer labels.',
            'The score is a cached margin-gradient proxy; per-input exact all-position native scores are not newly collected. This is descriptive overlap, not a causal pruning test.'
        ])
        fig.savefig(target/'within_vs_between_datasets.png',dpi=160); base.plt.close(fig)
        fig,axes=base.plt.subplots(2,3,figsize=(18,9),sharey=True)
        layer_fig,layer_axes=base.plt.subplots(2,3,figsize=(18,9),sharey=True)
        for col,model in enumerate(base.MODELS):
            for row,site in enumerate(['up_proj','down_proj']):
                a=axes[row,col]; la=layer_axes[row,col]
                if model not in models: a.set_title(model+' pending'); la.set_title(model+' pending'); continue
                for task in TASKS:
                    t=summary[summary.model.eq(model)&summary.module.eq(site)&summary['mode'].eq(mode)&summary.task.eq(task)].sort_values('top_fraction')
                    a.plot(t.top_fraction*100,t.mean_chance_corrected_overlap,marker='.',label=task)
                    t=df[df.model.eq(model)&df.module.eq(site)&df['mode'].eq(mode)&df.task.eq(task)&df.top_fraction.eq(.05)].sort_values('layer')
                    la.plot(t.layer,t.mean_overlap*100,marker='.',label=task)
                a.axhline(0,color='gray',ls=':'); a.set(title=f'{model} | {site}',xlabel='Highest-score directions selected (%)',ylabel='Chance-corrected mean overlap'); a.legend(fontsize=7,ncols=2)
                la.axhline(5,color='gray',ls=':',label='Approx. random-set overlap: 5%'); la.set(title=f'{model} | {site}',xlabel='Layer index (0 = first)',ylabel='Shared fraction of top-5% DEUs (%)'); la.legend(fontsize=6,ncols=3)
        fig.suptitle('Sensitivity to the definition of high score | '+mode)
        base.add_reading_guide(fig,[
            'Each dataset line averages pairwise overlap across its twelve samples and then across layers. X selects top 1%, 2%, 5%, 10% or 20% separately for each input.',
            'Y = (shared fraction - k/D) / (1 - k/D). Zero is the random-set expectation; one means identical selections. It can be negative.',
            'Chance correction prevents a larger chosen fraction from automatically appearing more stable just because random overlap increases. It does not remove format or answer-label confounds.',
            'Top = Up; bottom = Down; columns = models. Pairwise observations share samples and layers; no independent-pair significance test or confidence interval is claimed.'
        ])
        fig.savefig(target/'overlap_vs_top_fraction.png',dpi=160); base.plt.close(fig)
        layer_fig.suptitle('Same-dataset, different-input DEU overlap at every layer | '+mode)
        base.add_reading_guide(layer_fig,[
            'Each line is one dataset. At each layer, average the 66 distinct pairs of twelve inputs; Y is shared fraction of each input\'s highest-scoring 5% DEUs.',
            'X follows model layer index starting from zero. Top = Up; bottom = Down; columns = models. Grey 5% is the approximate random selection expectation.',
            'A different layer has a different DEU universe and scoring basis. Curves compare stability within each layer, not identity of the same direction across layers.',
            'Exact top sets, pair intersections, invalid/tied sample diagnostics and score definitions are preserved. These are descriptive prior calibration-data statistics.'
        ])
        layer_fig.savefig(target/'overlap_by_layer.png',dpi=160); base.plt.close(layer_fig)
        for model in models:
            meta=base.read(OUT/model/'samples.json'); cases=meta['cases']; fig,axes=base.plt.subplots(2,4,figsize=(18,9))
            up=load_aggregated(model,mode,'up_proj'); down=load_aggregated(model,mode,'down_proj')
            # Each layer and each projection receives equal weight; both have the same layer count.
            pooled=(up['sample_overlap_mean']+down['sample_overlap_mean'])/2
            for a,task in zip(axes.ravel(),TASKS):
                ids=meta['dataset_sample_indices'][task]; matrix=pooled[np.ix_(ids,ids)].copy(); np.fill_diagonal(matrix,np.nan)
                im=a.imshow(matrix*100,vmin=0,vmax=100,cmap='viridis'); a.set_xticks(range(12),[str(i) for i in range(12)],fontsize=6)
                a.set_yticks(range(12),[str(i) for i in range(12)],fontsize=6); a.set(title=task,xlabel='Input sample index',ylabel='Input sample index')
            fig.colorbar(im,ax=axes.ravel().tolist(),label='Top-5% selected-set overlap (%)',shrink=.85)
            fig.suptitle(f'{model}: same-dataset sample-pair overlap | {mode}')
            base.add_reading_guide(fig,[
                'Each panel is one dataset, with twelve calibration inputs indexed 0-11. Their complete prompts, IDs and correct-answer labels are saved in this model\'s samples.json.',
                'Each cell is the shared fraction of top-5% DEUs for two DIFFERENT inputs, averaged equally across layers and Up/Down. The self-pair diagonal is intentionally blank.',
                '100% means identical selected DEU sets; independent random selections average about 5%. All panels share a 0-100% scale; no input pair is selected because it looks stable.',
                'Sample indices are local to each dataset. Shared formatting or answer labels can raise overlap; these inputs were used in earlier calibration experiments.'
            ])
            folder=OUT/model/mode; folder.mkdir(exist_ok=True); fig.savefig(folder/'sample_pair_overlap_top05.png',dpi=160); base.plt.close(fig)
    report(summary,models)


def report(summary,models):
    lines=['# High-score DEU overlap across different inputs of the same dataset','',
        '## Scope and score','',
        'All three Qwen3 models are targeted: 4B, 8B and official 14B (the existing requested-13B proxy), all Up/Down layers. Each of eight reasoning datasets contributes twelve prior calibration inputs, so every dataset/layer/module has 66 different-input pairs. No new model inference, training or clustering is performed. GPU1 computes set intersections in a new tmux run.','',
        'The source is 20261207_033628_reasoning_deu_circuits_up_down screen arrays. All samples in one module share the SAME cached Gram-SVD basis, so no matching to a different/native SVD basis is attempted. These caches use the mean of (context-mean detector times context-mean gradient-effector) and (final-position detector times final-position gradient-effector). This is not the sum over all token positions of individual products used in the newer single-input native capture.','',
        r'$$c_i(x)=\tfrac12[d_i^{\mathrm{ctx}}(x)e_i^{\mathrm{ctx}}(x)+d_i^{\mathrm{last}}(x)e_i^{\mathrm{last}}(x)],\quad s_i^{\mathrm{original}}=|c_i|,\quad s_i^{\mathrm{neutral}}=|c_i|/\sigma_i.$$','',
        'Primary mode sigma_neutral follows the recent explicit-factor-removal diagnostic; original is a sensitivity control. The objective is the correct-option margin, so ranks depend on both the input and its labeled correct answer. Large negative and positive contributions both count as high score after taking the absolute value.','',
        r'$$S_k(x)=\operatorname{TopK}_i s_i(x),\quad O(x,y)=\frac{|S_k(x)\cap S_k(y)|}{k},\quad J(x,y)=\frac{|S_k(x)\cap S_k(y)|}{2k-|S_k(x)\cap S_k(y)|}.$$','',
        r'The random-set expectation is $\mathbb E[O]=k/D$. Chance-corrected overlap is $(O-k/D)/(1-k/D)$. The exact random Jaccard expectation is computed under the hypergeometric intersection distribution, not assumed equal to $k/D$.','',
        '## Safeguards','',
        '- Top fractions are 1%, 2%, 5%, 10% and 20%; k is their ceiling times the eligible module rank D. Main figures show 5%.','- Exclude directions with sigma/max(sigma) <=1e-6 in both modes. Save the eligible IDs and excluded count; normalize over the same universe for both score definitions.','- Break exact boundary ties by independent deterministic input-specific permutations before stable sorting. All-zero-score samples are unsupported rather than given artificially identical sets.','- Compare IDs only within the same model/layer/projection. The same integer rank in two modules is not treated as the same DEU.','- Within-dataset statistics exclude self-pairs. Between-dataset references include all cross-input pairs. Layer means receive equal weight.','- Same-versus-different correct-answer-label overlap is saved as a diagnostic. It does not fully remove answer/format confounds. No pairwise independent-sample significance claim is made.','- All inputs are the prior calibration split, not new held-out evaluation samples. High overlap is not proof of task-specific semantics, causal necessity, graph sufficiency or safe pruning.','',
        '## Figures','',
        '| Mode | Dataset/model overview | Within versus between datasets | Layer trajectories | Top-fraction sensitivity |','|---|---|---|---|---|']
    for mode in MODES:
        lines.append(f'| {mode} | [overview]({mode}/same_dataset_overlap_overview.png) | [comparison]({mode}/within_vs_between_datasets.png) | [layers]({mode}/overlap_by_layer.png) | [thresholds]({mode}/overlap_vs_top_fraction.png) |')
    lines+=['','## Completed model sample-pair figures','']
    for model in models:
        lines.append(f'- {model}: [sigma-neutral sample pairs]({model}/sigma_neutral/sample_pair_overlap_top05.png), [original-score sample pairs]({model}/original/sample_pair_overlap_top05.png). Exact examples are in [{model}/samples.json]({model}/samples.json).')
    lines+=['','## Primary top-5% summaries','', '| Model | Module | Dataset | Layers | Same-dataset overlap | Different-dataset overlap | Difference (pp) |','|---|---|---|---:|---:|---:|---:|']
    t=summary[summary['mode'].eq('sigma_neutral')&summary.top_fraction.eq(.05)]
    for r in t.itertuples(): lines.append(f'| {r.model} | {r.module} | {r.task} | {r.layers} | {100*r.mean_overlap:.2f}% | {100*r.mean_cross_dataset_overlap:.2f}% | {100*r.within_minus_cross:+.2f} |')
    lines+=['','[All layer/dataset statistics](all_per_layer_dataset_overlap.csv), [aggregated summaries](dataset_overlap_summary.csv). Per-module top-k IDs and exact intersection counts are stored under centrally ignored npz_artifacts. CSV, JSON, figures and this report remain outside the ignored array directory. Exact source files and score definitions are saved per module.','']
    (OUT/'report.md').write_text('\n'.join(lines))


def self_test():
    a=np.array([1,1,0,0]); b=np.array([0,1,1,0]); k=2
    intersection=int(a@b); assert intersection/k==.5 and intersection/(2*k-intersection)==1/3
    assert abs(random_jaccard(4,2)-7/18)<1e-12
    assert (k/4-k/4)/(1-k/4)==0
    print('Intersection/overlap/Jaccard and exact random baseline controls passed',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,default=OUT); p.add_argument('--model',choices=base.MODELS); p.add_argument('--self-test',action='store_true'); p.add_argument('--report',action='store_true'); a=p.parse_args(); OUT=a.out; OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(8); torch.backends.cuda.matmul.allow_tf32=False
    if a.self_test: self_test()
    elif a.report: generate()
    else:
        for model in ([a.model] if a.model else base.MODELS): run(model,torch.device('cuda'))
        base.save(OUT/'status.json',dict(state='complete',models=([a.model] if a.model else list(base.MODELS)),tasks=8,inputs_per_task=12,top_fractions=FRACTIONS)); (OUT/'report_complete').touch()

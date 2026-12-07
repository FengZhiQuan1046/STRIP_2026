#!/usr/bin/env python3
"""Summarize the eight DEU-pruning checks without further model inference."""

import sys as _npz_sys
from pathlib import Path as _NpzPath
_npz_repo = next(parent for parent in _NpzPath(__file__).resolve().parents
                 if (parent / "npz_storage.py").is_file())
_npz_sys.path.insert(0, str(_npz_repo))
from npz_storage import npz_path, npz_glob

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from deu_plot_layout import add_reading_guide


def read(path):
    return json.loads(path.read_text())


def corr(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:
        return 0.0
    return float(spearmanr(x,y).statistic)


def absolute_margin(metrics):
    return metrics[...,0]-metrics[...,1]


def analyze(folder):
    cases=read(folder/'cases.json')
    domains=list(dict.fromkeys(x['task'] for x in cases))
    groups=[np.array([c['task']==domain for c in cases]) for domain in domains]
    model_data=read(folder/'strategy.json')
    n=len(model_data['pool'])
    with np.load(npz_path(folder/'single_pairs.npz')) as archive:
        metrics=archive['metrics']
    kl=metrics[...,3]
    single=kl[1:n+1]
    by_task=np.stack([single[:,group].mean(-1) for group in groups])
    transfer=[corr(row, np.mean(np.delete(by_task,i,axis=0),axis=0)) for i,row in enumerate(by_task)]
    robust=np.argsort(by_task.max(0))[-4:]
    remaining_transfer=[]
    for i,row in enumerate(by_task):
        other=np.delete(by_task,i,axis=0)
        safe=np.argsort(other.max(0))[:-4]
        remaining_transfer.append(corr(row[safe],other.mean(0)[safe]))
    pair_masks=read(folder/'single_pairs.json')['masks'][n+1:]
    pool=[tuple(x) for x in model_data['pool']]
    pair_residual=np.stack([kl[1+n+i]-single[pool.index(tuple(a))]-single[pool.index(tuple(b))]
                            for i,(a,b) in enumerate(pair_masks)])
    margin=absolute_margin(metrics)
    margin_residual=np.stack([margin[1+n+i]-margin[1+pool.index(tuple(a))]
                             -margin[1+pool.index(tuple(b))]+margin[0]
                             for i,(a,b) in enumerate(pair_masks)])
    n_tail=len(robust)
    top_overlap=[sum(i in set(np.argsort(np.max(np.delete(by_task,j,axis=0),axis=0))[-n_tail:])
                     for i in np.argsort(row)[-n_tail:]) for j,row in enumerate(by_task)]
    prop=[]; conc_det=[]; conc_joint=[]; delta=[]; output=[]
    for path in sorted(npz_glob(folder, 'propagation_*.npz')):
        with np.load(npz_path(path)) as a:
            prop.append(np.median(a['relative_output_delta'],axis=(1,2)))
            j=np.abs(a['joint_after']-a['joint_before'][:,None])
            conc_det.extend(np.abs(a['detector_hhi_delta'][0]).mean(-1).tolist())
            conc_joint.extend(np.abs(a['joint_hhi_delta'][0]).mean(-1).tolist())
            delta.extend(j[0].mean((1,2)).tolist())
            output.extend(a['output_metrics'][1:,:,3].mean(-1).tolist())
    with np.load(npz_path(folder/'causal_positions.npz')) as a:
        margins=absolute_margin(a['metrics'])
        interaction=margins[:,:,1]-margins[:,:,3]-margins[:,:,0]+margins[:,:,2]
        ablation=absolute_margin(a['patch_back'])
        before=ablation[:,0]-ablation[:,1]
        after=ablation[:,0]-ablation[:,2]
        gains=np.abs(before)-np.abs(after)
        # Report the signed change in the absolute margin error, not a ratio near zero.
        selected_error_gains=np.mean(gains,axis=1)
        long=np.array([x['long'] for x in cases])
        scopes=interaction.mean(-1)
        length_interaction=np.mean(interaction[:,1,~long],axis=-1)*np.mean(interaction[:,1,long],axis=-1)
        actual=np.median(np.abs(interaction),axis=(0,2))
    rotated=read(folder/'rotation.json')
    single_rotation=[]; whole_rotation=[]
    for item in rotated:
        base=np.array(item['reference'])
        changed=np.array(item['rotated'])
        single_rotation.append(np.max(np.abs(base[1:3,:,3]-changed[1:3,:,3])))
        whole_rotation.append(np.max(np.abs(base[3,:,3]-changed[3,:,3])))
    with np.load(npz_path(folder/'precision.npz')) as data:
        bf=data['bf16'][...,3]; fp=data['fp32'][...,3]
        slot=np.max(np.abs(bf[0]-bf[1]))
        repeat=np.max(np.abs(bf[0]-bf[2]))
        precision=np.max(np.abs(bf[0]-fp[0]))
    strategy={}
    for item in model_data['folds']:
        strategy.setdefault(item['budget'],{}).setdefault(item['method'],[]).append(item['test_kl'])
    bootstrap={}
    rng=np.random.default_rng(29)
    folds=model_data['folds']
    for budget in (4,8):
        by_key={(item['task'],item['method']):item for item in folds if item['budget']==budget}
        bootstrap[budget]={}
        for method in ('recomputed_greedy','protected_local'):
            differences=[]
            for task in domains:
                baseline=by_key[(task,'one_shot')]
                chosen=by_key[(task,method)]
                values=np.array(baseline['test_metrics'])[:,3]-np.array(chosen['test_metrics'])[:,3]
                pairs_by_id={}
                for i,value in zip(chosen['test_indices'],values):
                    pairs_by_id.setdefault(cases[i]['example'],[]).append(value)
                differences.append([float(np.mean(group)) for group in pairs_by_id.values()])
            differences=np.array(differences)
            selected=rng.integers(0,differences.shape[1],size=(4000,*differences.shape))
            bootstrap[budget][method]=np.quantile(
                np.take_along_axis(differences[None],selected,axis=-1).mean(axis=(1,2)),[.025,.975]).tolist()
    # Optional physical low-rank deployment experiment if the second stage is available.
    deployed=folder/'physical.json'
    result=dict(tasks=domains, transfer=transfer, remaining_transfer=remaining_transfer, top4_overlap=top_overlap, bootstrap_kl_gain=bootstrap,
                pair_abs_margin_interaction=float(np.median(np.abs(margin_residual.mean(-1)))), worst_domains=np.max(by_task[:,robust],axis=0).tolist(),
                pair_abs_residual_median=float(np.median(np.abs(pair_residual.mean(-1)))),
                pair_abs_residual_max=float(np.max(np.abs(pair_residual.mean(-1)))),
                propagation_median=np.median(prop,axis=0).tolist(),
                patch_gain_median=float(np.median(selected_error_gains)),
                patch_improved=int((selected_error_gains>0).sum()),patch_n=len(selected_error_gains),
                scope_sign_agreement=float(np.mean(scopes[:,0]*scopes[:,1]>0)),
                length_sign_agreement=float(np.mean(length_interaction>0)),
                scope_median_abs_interaction=actual.tolist(),
                detector_hhi_vs_kl=corr(conc_det,output),joint_hhi_vs_kl=corr(conc_joint,output),
                delta_vs_kl=corr(delta,output),
                rotation_single_max=max(single_rotation),rotation_subspace_max=max(whole_rotation),
                slot_max=float(slot), repeat_max=float(repeat), precision_max=float(precision),
                strategy=strategy)
    if deployed.exists():
        result['physical']=read(deployed)
    veto_data=npz_path(folder/'risk_protection.npz')
    if veto_data.exists():
        trial_specs=read(folder/'risk_protection.json')['trials']
        with np.load(npz_path(veto_data)) as archive:
            raw=archive['metrics'][...,3].mean(-1)
        result['risk_protection']={}
        for budget in (4,8):
            chosen=[i for i,trial in enumerate(trial_specs) if trial['budget']==budget]
            paired=raw[chosen].reshape(-1,2)
            differences=paired[:,0]-paired[:,1]
            materially_different=(np.abs(differences)>1e-7)
            result['risk_protection'][budget]=dict(
                mean=paired.mean(0).tolist(),median=np.median(paired,axis=0).tolist(),
                p90=np.quantile(paired,.90,axis=0).tolist(),
                wins=int((differences>1e-7).sum()), losses=int((differences< -1e-7).sum()),
                unchanged=int((~materially_different).sum()), trials=len(paired))
    return result


def render(root):
    results={}
    for model in ('Qwen3-4B','Qwen3-8B','Qwen3-14B'):
        folder=root/model
        if (folder/'status.json').exists():
            results[model]=analyze(folder)
    (root/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    lines=['# Qwen3 DEU pruning follow-up','',
           'The evaluation covers subject–verb agreement, factual recall, single-digit addition, and prose completion. '
           'Each task contains eight examples, each tested with a short and a longer prefix. '
           'Mask selection holds out one task at a time. The pool contains 12 DEUs from the earlier pilot and 12 newly sampled DEUs. '
           'Results apply to these candidates, prompts, and rank budgets.','']
    if len(results)==3 and all('risk_protection' in data for data in results.values()):
        lines.extend(['## Practical findings','',
                      'Use all-position single-ablation KL across several tasks to identify high-risk directions, then allocate the pruning budget among the other directions. '
                      'Paired random masks measure how much this protection reduces tail losses. '
                      'The comparison between one-shot and recomputed greedy selection measures gains over the stronger baseline.','',
                      'Compare detector energy and singular-value ranking at the same rank in the physical low-rank benchmark. '
                      'The latency measurements cover replacement of three layers.',''])
    for model,data in results.items():
        lines.extend([f'## {model}','',
          f'- Cross-task Spearman correlations for single-removal rankings are {", ".join(f"{x:.2f}" for x in data["transfer"])}. '
          f'The four protected directions selected across tasks overlap the test-task top four by {data["top4_overlap"]}. '
          f'After excluding the high-risk directions selected on other tasks, correlations are {", ".join(f"{x:.2f}" for x in data["remaining_transfer"])}.',
          f'- Across 66 paired removals, the absolute departure from the sum of the single-removal KL values has median {data["pair_abs_residual_median"]:.4g} '
          f'and maximum {data["pair_abs_residual_max"]:.4g}. The median absolute paired-removal margin interaction is {data["pair_abs_margin_interaction"]:.4g}.',
          f'- Median relative MLP output perturbations one, two, four, and eight layers downstream are {", ".join(f"{x:.3g}" for x in data["propagation_median"])}.',
          f'- Patch-back reduces the mean absolute margin error for {data["patch_improved"]}/{data["patch_n"]} candidates. The median improvement is {data["patch_gain_median"]:+.4g}.',
          f'- Interaction signs agree in {data["scope_sign_agreement"]:.0%} of last-position versus all-position comparisons and {data["length_sign_agreement"]:.0%} of short versus long comparisons.',
          f'- Absolute ΔHHI has a Spearman correlation with held-out KL of {data["detector_hhi_vs_kl"]:+.2f} for detector scores and {data["joint_hhi_vs_kl"]:+.2f} for joint contributions.',
          f'- After rotating a nearly degenerate pair, the maximum per-prompt KL difference is {data["rotation_single_max"]:.3g} for one direction and {data["rotation_subspace_max"]:.3g} for the two-dimensional subspace.',
          f'- The maximum per-prompt KL differences for repeating BF16, swapping batch slots, and switching to FP32 are {data["repeat_max"]:.3g}, {data["slot_max"]:.3g}, and {data["precision_max"]:.3g}.','',
          '| DEUs removed | Strategy | Mean held-out KL | Worst-task KL |',
          '| ---: | --- | ---: | ---: |'])
        for budget,strategies in data['strategy'].items():
            for method,folds in strategies.items():
                lines.append(f'| {budget} | {method} | {np.mean(folds):.6g} | {max(folds):.6g} |')
        if 'risk_protection' in data:
            lines.extend(['','| DEUs removed | P90 KL without protection | P90 KL with protection | Better / worse / unchanged |',
                          '| ---: | ---: | ---: | ---: |'])
            for budget,row in data['risk_protection'].items():
                lines.append(f'| {budget} | {row["p90"][0]:.5g} | {row["p90"][1]:.5g} | '
                             f'{row["wins"]} / {row["losses"]} / {row["unchanged"]} |')
            lines.extend(['','Paired masks use the same random ordering. The protected arm skips four high-risk directions identified on the other three tasks.'])
        if 'physical' in data:
            lines.extend(['','| Physical low-rank method | Rank retained | Held-out KL | Prefill ms | Decode ms | Peak GPU memory MiB | Evaluated weights MiB |',
                          '| --- | ---: | ---: | ---: | ---: | ---: | ---: |'])
            for item in data['physical']['rows']:
                lines.append(f'| {item["method"]} | {item["rank_ratio"]:.0%} | {item["kl"]:.5g} | '
                             f'{item["prefill_ms"]:.2f} | {item["decode_ms"]:.2f} | '
                             f'{item["peak_mib"]:.1f} | {item["weight_mib"]:.1f} |')
        lines.extend(['',f'[Per-trial strategies and masks]({model}/strategy.json) · [Four-condition experiment labels]({model}/causal_positions.json) · '
                      f'[Raw near-degenerate rotation results]({model}/rotation.json)',''])
    pilot_check=root/'pilot_concentration_check.json'
    if pilot_check.exists():
        lines.extend(['## Concentration check on the larger pilot','',
                      'The preceding concentration correlations use the smaller multi-task sample. The table below uses the original adjacent-layer pilot and reports the median across layers of the within-layer Spearman correlation between mean held-out absolute ΔHHI and output KL.','',
                      '| Model | Interventions | Detector ΔHHI | Joint ΔHHI |',
                      '| --- | ---: | ---: | ---: |'])
        for model, item in read(pilot_check).items():
            detector,joint=item['within_layer_median_rho'][:2]
            lines.append(f'| {model} | {item["interventions"]} | {detector:+.3f} | {joint:+.3f} |')
        lines.extend(['','[Original pilot concentration check](pilot_concentration_check.json)',''])
    if results:
        fig,axes=plt.subplots(1,len(results),figsize=(5*len(results),4.5),squeeze=False,constrained_layout=True)
        for ax,(model,data) in zip(axes[0],results.items()):
            strategies=data['strategy'][4]
            xs=np.arange(len(strategies))
            ax.bar(xs,[np.mean(v) for v in strategies.values()])
            ax.scatter(xs,[max(v) for v in strategies.values()],color='black',label='Worst task')
            ax.set(title=model,ylabel='Held-out KL',xlabel='Pruning strategy')
            ax.set_xticks(xs,labels=[x.replace('_','\n') for x in strategies])
            ax.legend()
        fig.suptitle('Pruning strategy transfer across held-out tasks')
        add_reading_guide(fig,['X-axis: strategy used to remove four DEUs from the same 24 candidates.',
                 'Y-axis: KL divergence from the unpruned model. Bars average four held-out tasks. Dots mark the worst task.',
                 'Each task is excluded from mask selection in its own fold. Lower KL is better.'])
        fig.savefig(root/'strategy.png',dpi=150)
        plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
        for model,data in results.items():
            axes[0,0].plot(data['tasks'],data['transfer'],'o-',label=model)
            axes[0,1].plot([1,2,4,8],data['propagation_median'],'o-',label=model)
        axes[0,0].set(title='Cross-task transfer',xlabel='Held-out task',ylabel='Spearman correlation')
        axes[0,0].legend()
        axes[0,1].set(title='Downstream propagation',xlabel='Layers after pruning',ylabel='Relative output-vector change')
        axes[0,1].set_xticks([1,2,4,8])
        xs=np.arange(len(results))
        axes[1,0].bar(xs-.18,[d['detector_hhi_vs_kl'] for d in results.values()],.36,label='Detector')
        axes[1,0].bar(xs+.18,[d['joint_hhi_vs_kl'] for d in results.values()],.36,label='Detector × effector')
        axes[1,0].set(title='Concentration vs. output loss',ylabel='Spearman correlation')
        axes[1,0].legend()
        axes[1,1].bar(xs-.18,[d['rotation_single_max'] for d in results.values()],.36,label='Single DEU')
        axes[1,1].bar(xs+.18,[d['rotation_subspace_max'] for d in results.values()],.36,label='Two-dimensional subspace')
        axes[1,1].set(title='Sensitivity to basis rotation',ylabel='Max. absolute KL change')
        axes[1,1].legend()
        for ax in axes[1]:
            ax.set_xticks(xs,labels=list(results))
            ax.set_xlabel('Model')
        fig.suptitle('What changes after a DEU is removed?')
        add_reading_guide(fig,[
            'Top left: single-DEU pruning costs estimated on three tasks are compared with costs on the fourth.',
            'Top right: relative change in the last-position MLP output vector at offsets of 1, 2, 4, and 8 layers.',
            'Bottom left: ranking correlation between absolute concentration change and held-out output KL.',
            'Bottom right: largest change in KL after rotating the basis of a near-degenerate singular pair.',
        ])
        fig.savefig(root/'diagnostics.png',dpi=150)
        plt.close(fig)
        lines.extend(['[Cross-task strategy comparison](strategy.png)','[Pruning diagnostics](diagnostics.png)','[Machine-readable summary](summary.json)'])
        risk_models={model:data['risk_protection'] for model,data in results.items() if 'risk_protection' in data}
        if risk_models:
            fig,axes=plt.subplots(1,2,figsize=(10,4.3),constrained_layout=True)
            xs=np.arange(len(risk_models))
            for ax,budget in zip(axes,(4,8)):
                values=np.array([data[budget]['p90'] for data in risk_models.values()])
                ax.bar(xs-.18,values[:,0],.36,label='Random')
                ax.bar(xs+.18,values[:,1],.36,label='Random + high-risk veto')
                ax.set(title=f'Remove {budget} DEUs',xlabel='Model',ylabel='90th percentile held-out KL',yscale='log')
                ax.set_xticks(xs,labels=list(risk_models))
                ax.legend()
            fig.suptitle('Does protecting high-risk DEUs reduce bad pruning outcomes?')
            add_reading_guide(fig,[
                'X-axis: model. Left and right panels use different but fixed removal budgets.',
                'Y-axis: 90th percentile KL across 48 paired trials per budget (log scale). Lower is better.',
                'Both arms share each random order. The veto skips four high-risk DEUs identified on the other three tasks.',
            ])
            fig.savefig(root/'risk_protection.png',dpi=150)
            plt.close(fig)
            lines.append('[Tail loss with high-risk protection](risk_protection.png)')


    (root/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    render(parser.parse_args().root)

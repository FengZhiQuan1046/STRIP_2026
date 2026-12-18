#!/usr/bin/env python3
"""Verify and summarize the three-model reasoning circuit experiment."""

import sys as _npz_sys
from pathlib import Path as _NpzPath
_npz_repo = next(parent for parent in _NpzPath(__file__).resolve().parents
                 if (parent / 'core/npz_storage.py').is_file())
_npz_sys.path.insert(0, str(_npz_repo))
from core.npz_storage import npz_path, npz_glob

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from deu_circuits import MODELS, ROOT, SITES, TASKS, save

sys.path.insert(0,str(ROOT/'reference/NaNA_reproduce'))
from deu_plot_layout import add_reading_guide


def read(path):
    return json.loads(path.read_text())


def mean(values):
    return float(np.mean(values))


def bounds(values,rng):
    values=np.asarray(values)
    draws=rng.choice(values,size=(4000,len(values)),replace=True)
    return np.quantile(draws.mean(axis=1),[.025,.975]).tolist()


def longest(flags):
    result=run=1
    for flag in flags:
        run=run+1 if flag else 1
        result=max(run,result)
    return result


def ratings(entity):
    if entity is None:
        return None
    return [entity[f'{sign}_judge']['label'] for sign in ('positive','negative')]


def summarize(folder):
    cases=read(folder/'cases.json')
    inventory=read(folder/'inventory.json')
    paths=read(folder/'paths.json')
    raw=read(folder/'causal.json')
    unassigned=read(folder/'unassigned.json')
    sound=read(folder/'status.json')
    lexical_path=folder/'semantic_judge.json'
    lexical=read(lexical_path)['results'] if lexical_path.exists() else {}
    refit_path=folder/'causal_refit.json'
    refits=read(refit_path) if refit_path.exists() else {}
    holdout=[case for case in cases if case['split']=='eval']
    fit=[case for case in cases if case['split']=='fit']
    assert {row['id'] for row in fit}.isdisjoint(row['id'] for row in holdout)
    assert len(holdout)==8*sound['samples_per_split']
    layers=max(item['layer'] for item in inventory)+1
    sites=tuple(dict.fromkeys(item['module'] for item in inventory))
    assert {(row['layer'],row['module']) for row in inventory} == {
        (layer,site) for layer in range(layers) for site in sites
    } and len(inventory)==layers*len(sites)
    assert len(list(npz_glob(folder/'screen', '*.npz')))==len(inventory)
    ranks={module:sum(item['rank'] for item in inventory if item['module']==module) for module in sites}
    assert sum(ranks.values())==unassigned['total_deus']
    rng=np.random.default_rng(273)
    tasks={}
    for task in TASKS:
        source=raw[task]
        indices=np.asarray(source['task_indices'])
        assert all(holdout[i]['task']==task for i in indices)
        path=paths[task]
        assert [node[0] for node in path]==list(range(layers))
        assert len(source['edges'])==layers-1 and len(source['singleton_metrics'])==layers
        group=np.asarray(source['group_metrics']['margin_drop'])
        group_kl=np.asarray(source['group_metrics']['kl'])
        controls=np.stack([np.asarray(control['metrics']['margin_drop']) for control in source['matched_groups']])
        singles=np.stack([np.asarray(single['metrics']['margin_drop']) for single in source['singleton_metrics']])
        local=group[indices]
        outside=np.delete(group,indices)
        ref=controls[:,indices].mean(axis=0)
        edges=[]
        for edge in source['edges']:
            clean=np.asarray(edge['baseline'])
            delta=np.asarray(edge['ablated'])-clean
            random=np.asarray(edge['control_ablated'])-clean
            scale=max(float(np.sqrt(np.mean(clean**2))),1e-8)
            result=(np.abs(delta)-np.abs(random))/scale
            edges.append(dict(excess=mean(result),positive_cases=int((result>0).sum()),
                              stronger=len(result)>0 and mean(result)>.01 and mean(result>0)>=.75))
        item=dict(target_margin_drop=mean(local),off_task_margin_drop=mean(outside),
                  matched_group_margin_drop=mean(ref),excess_ci=bounds(local-ref,rng),
                  strongest_single=max(np.mean(singles,axis=1)).item(),
                  single_abs_mean_p90=float(np.quantile(np.mean(np.abs(singles),axis=1),.9)),
                  group_accuracy=mean(np.asarray(source['group_metrics']['correct'])[indices]),
                  baseline_accuracy=mean(np.asarray(source['group_metrics']['baseline_correct'])[indices]),
                  kl=mean(group_kl[indices]),edge_count=len(edges),
                  above_control_edges=sum(edge['stronger'] for edge in edges),
                  longest_contiguous=longest(edge['stronger'] for edge in edges),
                  edge_excess_median=float(np.median([edge['excess'] for edge in edges])),
                  group_over_best_single=mean(local)-float(max(np.mean(singles,axis=1))),
                  site_counts={site:sum(node[1]==site for node in path) for site in SITES})
        if task in refits:
            refined=refits[task]
            npath=refined['path']
            assert [node[0] for node in npath]==list(range(layers))
            assert set(refined['train_case_ids']).isdisjoint(refined['eval_case_ids'])
            flags=[]
            for edge in refined['edges']:
                clean=np.asarray(edge['baseline'])
                excess=np.abs(np.asarray(edge['ablated'])-clean)-np.abs(np.asarray(edge['control_ablated'])-clean)
                relative=excess/max(float(np.sqrt(np.mean(clean**2))),1e-8)
                flags.append(mean(relative)>.01 and mean(relative>0)>=.75)
            rgroup=np.asarray(refined['group_metrics']['margin_drop'])
            rcontrol=np.asarray(refined['control_metrics']['margin_drop'])
            item.update(refit=dict(margin_drop=mean(rgroup),control_margin_drop=mean(rcontrol),
                                   other_margin_drop=mean(refined['other_task_metrics']['margin_drop']),
                                   excess_ci=bounds(rgroup-rcontrol,rng),
                                   above_control_edges=sum(flags),edge_count=len(flags),
                                   longest_contiguous=longest(flags),
                                   path_switches=sum(a!=b for a,b in zip(path,npath))))
        if task in lexical:
            ratings_task=lexical[task]
            local_ratings=[ratings(row['contextual']) for row in ratings_task['singletons']]
            native_ratings=[ratings(row['native']) for row in ratings_task['singletons'] if row['native']]
            group_rating=ratings(ratings_task['group'])
            control_rating=ratings(ratings_task['control'])
            individual=np.asarray([x['metrics']['margin_drop'] for x in ratings_task['singletons']])
            refined_single=individual.mean(axis=1)
            residual=rgroup-individual.sum(axis=0)
            assert [x['node'] for x in ratings_task['singletons']]==refits[task]['path']
            item['refit'].update(strongest_single=float(max(refined_single)),
                                 group_over_best_single=mean(rgroup)-float(max(refined_single)),
                                 additive_residual=mean(residual),additive_residual_ci=bounds(residual,rng),
                                 low_single_effect_count=int((np.abs(refined_single)<.1).sum()))
            item.update(group_rating=group_rating,control_rating=control_rating,
                        group_themes=[ratings_task['group'][sign+'_judge'].get('theme') for sign in ('positive','negative')],
                        contextual_single_high=sum('High' in x for x in local_ratings),
                        contextual_single_low=sum(x==['Low','Low'] for x in local_ratings),
                        native_single_high=sum('High' in x for x in native_ratings),native_n=len(native_ratings),
                        strict_lexical_emergence=('High' in group_rating and 'High' not in control_rating and
                          all('High' not in x for x in local_ratings) and item['refit']['excess_ci'][0]>0),
                        example_positive=[entry['token'] for entry in ratings_task['group']['positive'][:8]])
        tasks[task]=item
    extra_path=folder/'unassigned_matched.json'
    unassigned_scores={}
    if extra_path.exists():
        for arm in read(extra_path):
            assert len(arm['nodes'])==read(folder/'unassigned_refit.json')['group_members']
            assert not {tuple(node) for node in arm['nodes']}&{tuple(node) for group in refits.values() for node in group['path']}
        arms=read(extra_path)
        unassigned_scores=dict(
            kl_by_seed=[mean(arm['metrics']['kl']) for arm in arms],
            accuracy_by_seed=[mean(arm['metrics']['correct']) for arm in arms])
    refit_keep={}
    if (folder/'unassigned_refit.json').exists():
        declaration=read(folder/'unassigned_refit.json')
        keep=declaration['remove_all_unassigned']
        refit_keep=dict(grouped=declaration['group_members'],kl=mean(keep['kl']),accuracy=mean(keep['correct']))
    removed=unassigned['remove_all_unassigned']
    return dict(layers=layers,ranks=ranks,total_deus=sum(ranks.values()),grouped=unassigned['group_members'],
                baseline_accuracy=mean(removed['baseline_correct']),retain_only_kl=mean(removed['kl']),
                retain_only_accuracy=mean(removed['correct']),matched_unassigned=unassigned_scores,
                groups=tasks,refit_keep=refit_keep,gpu=sound['gpu'],samples_per_split=sound['samples_per_split'])


def render(root):
    results={name:summarize(root/name) for name in MODELS if (root/name/'status.json').is_file()}
    save(root/'summary.json',results)
    sites=tuple(site for site in SITES if any(site in d['ranks'] for d in results.values()))
    scope_path=root/'projection_scope.txt'
    up_down_only=(sites==('up_proj','down_proj') or
                  (not sites and scope_path.exists() and scope_path.read_text().strip()=='up-down'))
    lines=[
        '# Reasoning DEU circuits across Qwen3'+(' (MLP Up/Down only)' if up_down_only else ''),'',
        'Reference alignment: static Up-detector and Down-effector token coherence in NaNA Section 2.2 and Appendix E.2 is the primary semantic definition. '
        'The local-judge contextual ratings below are an exploratory extension. The strict lexical-emergence filter is a project-defined group hypothesis. '
        '[Reference-aligned protocol](../../nana_interpretability_protocol.md)','',
        'The experiment uses the STRIPv3 data pipeline from run_reasoning.py and calls get_rows, check_disjoint, and tokenize directly. '
        'The eight tasks are ARC-Challenge, ARC-Easy, BoolQ, OpenBookQA, PIQA, SIQA, WinoGrande, and HellaSwag. '
        'The experiment uses a fixed sample of 12 examples from each original train and evaluation split per task. Answer margin is the correct-option logit minus the log-sum-exp of the other options.','',
        ('Screening and ablation cover MLP up and down projections across all layers. Q/K/V/O and the MLP gate retain their original weights, including in retain-only tests. '
         if up_down_only else
         'Screening covers all reduced-SVD directions in Q/K/V/O and MLP up/down projections across all layers. ') +
        'The calibration proxy combines detector activations and the projected answer-margin gradient. '
        'For each task, the calibration proxy and the co-variation of adjacent-layer detectors select a candidate path spanning the first through last layers. '
        'Paths may share members. Pairwise interventions are limited to shortlisted directions.','',
        'Causal refitting uses two candidates in the same projection per layer and tests two sources against two targets for each pair of adjacent layers. '
        'Dynamic programming selects paths using intervention effects on three training prompts. Held-out prompts are then used to evaluate each edge. '
        'Semantic ratings and random unassigned controls use the refitted paths.','',
        'Each candidate edge is tested on four held-out prompts. Under the exploratory edge criterion, '
        'the mean excess absolute detector perturbation over the control must exceed 1% of the baseline RMS, and the source must exceed the same-projection alternative on at least three prompts. '
        'The tables show how many edges pass and the length of the longest supported contiguous segment.','',
        'Causal token lists use mean pre-ablation minus post-ablation logits from the full model. For residual-output projections in scope, the raw results also include NaNA-style token lists generated via a direct LM-head projection. '
        'For the other projections, causal token lists reflect the intervening attention or gating operations. The same local Qwen3-4B judge applies a fixed High/Medium/Low rubric to the token lists. '
        'This exploratory proxy uses a different judge from the original experiment. The 4B evaluation uses the model family member that serves as the judge.','',
        'A strict lexical-emergence candidate must have a High rating on at least one side of the group, with zero High ratings on the same-size reference group and all individual causal token lists. '
        'In addition, the lower bound of the paired bootstrap interval for the excess held-out margin drop over the reference group must be positive. '
        'The functional interaction is measured separately by subtracting the sum of individual ablation margin drops from the group ablation margin drop.','',
    ]
    completed=sum((root/name/'semantic_judge.json').is_file() for name in MODELS)
    if completed==len(MODELS):
        lines[2:2]=['**Status: analysis and semantic ratings are complete for all three models.**','']
    elif (root/'run_failed').exists():
        lines[2:2]=['**Status: the run stopped. Available partial results are shown below.**','',
                    '[Screening and causal-test log](console.log) · [Causal refitting and semantic-rating log](semantics.log)','']
    else:
        lines[2:2]=[f'**Status: in progress. Full screening and initial causal tests complete for {len(results)}/3 models. '
                    f'Semantic ratings complete for {completed}/3 models.**','']
    for name,d in results.items():
        inventory=', '.join(f'{site} {count:,}' for site,count in d['ranks'].items())
        lines += [f'## {name}','',f'Screened directions by projection: {inventory}.','',
            f'Screened **{d["total_deus"]:,}** directions. The union of the proposed paths contains **{d["grouped"]:,}** directions. '
            f'Retaining only that union changes held-out accuracy from **{d["baseline_accuracy"]:.1%}** to '
            f'**{d["retain_only_accuracy"]:.1%}**, with KL **{d["retain_only_kl"]:.4g}**.','',
            '| Task | Group margin drop | Control | Strongest single DEU | Off-task margin drop | Edges passing | Longest supported segment (layers) |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for task,r in d['groups'].items():
            lines.append(f'| {task} | {r["target_margin_drop"]:+.4f} | {r["matched_group_margin_drop"]:+.4f} | '
                         f'{r["strongest_single"]:+.4f} | {r["off_task_margin_drop"]:+.4f} | '
                         f'{r["above_control_edges"]}/{r["edge_count"]} | {r["longest_contiguous"]} |')
        if d['refit_keep']:
            refined=d['refit_keep']
            lines += ['',f'The union of refitted paths contains **{refined["grouped"]}** directions. Retaining only these directions yields accuracy '
                      f'**{refined["accuracy"]:.1%}** and KL **{refined["kl"]:.4g}**.','',
                      '| Causal refit | Group margin drop | Same-site alternative | Strongest single DEU | Excess over sum of single ablations | Off-task margin drop | Edges passing | Longest supported segment (layers) | Semantic rating +/− | High-rated individuals |',
                      '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |']
            for task,r in d['groups'].items():
                sub=r['refit']
                peak=f'{sub["strongest_single"]:+.4f}' if 'strongest_single' in sub else '—'
                residual=f'{sub["additive_residual"]:+.4f}' if 'additive_residual' in sub else '—'
                lines.append(f'| {task} | {sub["margin_drop"]:+.4f} | {sub["control_margin_drop"]:+.4f} | '
                             f'{peak} | {residual} | {sub["other_margin_drop"]:+.4f} | {sub["above_control_edges"]}/{sub["edge_count"]} | {sub["longest_contiguous"]} | '
                             f'{"/".join(r.get("group_rating",["pending"]))} | {r.get("contextual_single_high","—")} |')
            lines += ['', f'[Causal refitting and raw interventions]({name}/causal_refit.json)']
        if d['matched_unassigned']:
            lines += ['', 'Five control masks remove as many unassigned directions as there are directions in the path union. '
                      f'Median held-out KL across those masks is **{np.median(d["matched_unassigned"]["kl_by_seed"]):.4g}**.']
        if all('strict_lexical_emergence' in row for row in d['groups'].values()):
            lines += ['', f'Candidates meeting the strict lexical-emergence criterion: **{sum(x["strict_lexical_emergence"] for x in d["groups"].values())}/8**.']
        if any('group_themes' in row for row in d['groups'].values()):
            for task,item in d['groups'].items():
                if any(item['group_themes']):
                    lines.append(f'- {task} positive/negative semantic themes: {item["group_themes"]}.')
        lines += ['', f'[Per-task interventions and edges]({name}/causal.json) · [Full rank inventory]({name}/inventory.json) · '
                      f'[Full-depth candidate paths]({name}/paths.json)']
        if (root/name/'semantic_judge.json').exists():
            lines.append(f'[Raw token lists and semantic ratings]({name}/semantic_judge.json) · [Matched unassigned controls]({name}/unassigned_matched.json)')
        lines.append('')
    if results:
        fig,axes=plt.subplots(1,len(results),figsize=(5*len(results),4.6),squeeze=False,constrained_layout=True)
        for ax,(model,d) in zip(axes[0],results.items()):
            rows=list(d['groups'].values())
            x=np.arange(len(rows))
            ax.bar(x-.24,[row['target_margin_drop'] for row in rows],.24,label='Full path')
            ax.bar(x,[row['matched_group_margin_drop'] for row in rows],.24,label='Matched group')
            ax.bar(x+.24,[row['strongest_single'] for row in rows],.24,label='Strongest member')
            ax.set(title=model,xlabel='Held-out reasoning dataset',ylabel='Answer margin drop')
            ax.set_xticks(x,labels=list(TASKS),rotation=45,ha='right')
            ax.legend(fontsize=8)
        fig.suptitle('Does a full-depth DEU path affect its target task?')
        add_reading_guide(fig,[
            'X-axis: reasoning dataset. Each full-depth path was selected using that dataset’s training examples.',
            'Y-axis: mean held-out answer margin (clean minus ablated). Positive means the removed DEUs supported the answer.',
            'Full path (blue): remove all DEUs on the training-selected candidate path together.',
            'Matched group (orange): average three control removals. Each replaces each path DEU with an alternative in the same layer and projection.',
            'Strongest member (green): the largest mean margin drop among separate removals of one path DEU at a time.',
        ])
        fig.savefig(root/'causal_effects.png',dpi=150)
        plt.close(fig)
        lines += ['[Cross-model causal effects](causal_effects.png) · [Machine-readable summary](summary.json)']
        refitted=[(name,d) for name,d in results.items() if d['refit_keep']]
        if refitted:
            from matplotlib.colors import BoundaryNorm, ListedColormap
            fig,axes=plt.subplots(len(refitted),1,figsize=(12,2.5*len(refitted)),squeeze=False,constrained_layout=True)
            colors=dict(zip(SITES,['#287b9a','#e69f00','#137d69','#b05d2e','#7b62a3','#5c6975']))
            labels=dict(zip(SITES,['Q — Query','K — Key','V — Value','O — Attention output',
                                   'UP — MLP expansion','DOWN — MLP contraction']))
            palette=ListedColormap([colors[site] for site in sites])
            for ax,(name,d) in zip(axes[:,0],refitted):
                paths=read(root/name/'causal_refit.json')
                codes=np.array([[sites.index(node[1]) for node in paths[task]['path']] for task in TASKS])
                image=ax.imshow(codes,aspect='auto',cmap=palette,norm=BoundaryNorm(np.arange(len(sites)+1)-.5,len(sites)))
                ax.set(title=name,xlabel='Layer ID (zero-based)',ylabel='Reasoning dataset')
                ax.set_yticks(np.arange(len(TASKS)),labels=list(TASKS))
            scale=fig.colorbar(image,ax=axes[:,0].tolist(),ticks=range(len(sites)),label='Projection')
            scale.ax.set_yticklabels([labels[site] for site in sites])
            fig.suptitle('Causally refitted full-depth candidate paths')
            add_reading_guide(fig,[
                'X-axis: model layer, from first to last. Y-axis: reasoning dataset and its candidate path.',
                'Color shows which projection contains the selected DEU. Full DEU IDs are in causal_refit.json.',
                *([] if up_down_only else [
                    'Attention colors: Q projects queries, K projects keys, V projects values, and O projects the attention output.',
                ]),
                'MLP colors: UP maps to the intermediate dimension, and DOWN maps back to the residual stream.',
                'Paths are selected using train-set interventions. Held-out edge support is reported separately.',
            ])
            fig.savefig(root/'path_modules.png',dpi=150)
            plt.close(fig)
            lines.append('[Refitted paths and projection types](path_modules.png)')

    (root/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('root',type=Path)
    render(parser.parse_args().root)

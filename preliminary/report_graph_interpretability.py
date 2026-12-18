#!/usr/bin/env python3
"""English report and fully annotated figures for graph interpretability tests."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'reference/NaNA_reproduce'))
from core.npz_storage import npz_path
from deu_plot_layout import add_reading_guide
from deu_circuits import MODELS
from validate_graph_interpretability import CONCEPTS, auc


def read(path):
    return json.loads(path.read_text())


def average(values):
    return float(np.mean(values))


def selectivity(drops,labels,cases):
    values=[]
    for task in dict.fromkeys(c['task'] for c in cases):
        mask=np.array([c['task']==task for c in cases])
        positive=drops[mask&labels]
        negative=drops[mask&~labels]
        if min(len(positive),len(negative))>=2:
            values.append(positive.mean()-negative.mean())
    return None if not values else float(np.mean(values))


def bootstrap_interval(values):
    values=np.asarray(values)
    draws=np.random.default_rng(1931).choice(values,size=(4000,len(values)),replace=True).mean(1)
    return np.quantile(draws,[.025,.975]).tolist()


def semantic_high(entity):
    return any(entity[sign+'_judge']['label']=='High' for sign in ('positive','negative'))


def render(root):
    root.mkdir(parents=True,exist_ok=True)
    lines=['# Exploratory semantic and functional diagnostics of adaptive Up/Down graphs','',
           '## Relationship to the NaNA reference','',
           'NaNA Section 2.2 interprets static vocabulary projections of Up right singular vectors and Down left singular vectors. '
           'Appendix E.2 / Figure 9 uses GPT-4o-mini to rate semantic consistency on both signs. '
           'Appendix K.1 analyzes highly interpretable detectors and effectors. '
           'Reference-aligned member interpretation is pending for this experiment.','',
           'The results below use contextual ablation readouts, a local Qwen3-4B judge, keyword labels, and intervention diagnostics. '
           'Their existing scores retain the original exploratory protocol. '
           '[Reference-aligned protocol](../../nana_interpretability_protocol.md) · '
           '[Reference PDF](../../../reference/5974_SVD_as_a_Fast_Interpretab.pdf)','',
           'Graph membership is frozen from the earlier adaptive experiment. New examples are sampled from the same STRIPv3 loader, '
           'excluding all original graph-building and graph-evaluation IDs. Each of eight datasets contributes 32 fresh calibration '
           'and 32 fresh test examples. Graph selection and validation therefore use separate examples.','',
           'Five concept labels are reproducible keyword rules: negation, quantity, time, physical vocabulary, and social vocabulary. '
           'They are exploratory lexical labels. A concept selects one graph and one activation orientation on fresh calibration data only. '
           'Activation averages absolute detector coefficients normalized by calibration RMS, first within each layer and then across layers.','',
           'Causal tests remove the graph at all positions. Three independently sampled controls match its node count in every layer and projection '
           'and exclude every task graph member. Each individual member is tested on the same eight fresh task examples as the group token readout.','',
           'Controlled negation tests contain 12 factual categories, positive and negated forms, and swapped answer orders: 48 prompts total. '
           'Targets are known from construction. These measure sensitivity to negation across these templates. '
           'Patch-back restores clean detector coefficients at the final position of every removed graph projection. Earlier positions remain ablated. '
           'This is a within-example rescue test. Cross-example interchange is a separate experiment.','',
           'A fixed local Qwen3-4B judge rates causal top-20 token lists with a High/Medium/Low rubric. '
           'These ratings use an exploratory judge and include self-evaluation for 4B. '
           'Large group effects and token coherence alone do not establish semantic specificity.','']
    summary={}
    for name in MODELS:
        directory=root/name
        if not (directory/'causal_tests.json').exists():
            lines.extend([f'## {name}','','Status: pending.',''])
            continue
        raw=read(directory/'causal_tests.json')
        cases=read(directory/'cases.json')
        tests=[c for c in cases if c['split']=='test']
        pairs=read(directory/'minimal_pairs.json')
        concepts=read(directory/'concept_discovery.json')
        lexical=read(directory/'semantic_judge.json')['results'] if (directory/'semantic_judge.json').exists() else {}
        data={}
        lines += [f'## {name}','','| Graph task | Members | Test margin drop | Matched drop | Negation selectivity | Group rescue | Contextual High members (local judge) |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for task,row in raw.items():
            drops=np.asarray(row['all_test_metrics']['margin_drop'])
            control=np.mean([x['margin_drop'] for x in row['matched_metrics']],axis=0)
            minimal=row['minimal']
            negated=np.array([c['negated'] for c in pairs])
            effect=np.asarray(minimal['group']['margin_drop'])
            reference=np.asarray(minimal['control']['margin_drop'])
            # Pair positive/negative prompts while preserving category and answer order.
            contrast=(effect-reference)[negated].reshape(12,2).mean(1)-(effect-reference)[~negated].reshape(12,2).mean(1)
            rescue=np.abs(effect)-np.abs(np.asarray(minimal['group_patch_last']['margin_drop']))
            single=np.array([entry['metrics']['margin_drop'] for entry in row['singletons']])
            local_ids=[next(i for i,c in enumerate(tests) if c['id']==identity) for identity in row['singleton_case_ids']]
            group_local=drops[local_ids]
            matched_local=control[local_ids]
            high=None
            emergence=None
            if task in lexical:
                high=sum(semantic_high(entry['contextual']) for entry in lexical[task]['singletons'])
                emergence=semantic_high(lexical[task]['group']) and high==0 and not semantic_high(lexical[task]['control'])
            data[task]=dict(members=len(row['nodes']),test_margin_drop=average(drops),matched_margin_drop=average(control),
                negation_selectivity=average(contrast),negation_selectivity_ci=bootstrap_interval(contrast),negation_positive_pairs=int((contrast>0).sum()),
                rescue=average(rescue),rescue_positive_prompts=int((rescue>0).sum()),
                strongest_single=average(single.mean(1).max()),group_local=average(group_local),
                matched_local=average(matched_local),group_vs_matched_ci=bootstrap_interval(group_local-matched_local),group_minus_sum_singles=average(group_local-single.sum(0)),
                individual_high=high,lexical_emergence=emergence,
                reference_aligned_member_interpretation='pending',
                concept_selectivity={concept:selectivity(drops-control,
                    np.array([c['concepts'][concept] for c in tests]),tests) for concept in CONCEPTS})
            item=data[task]
            lines.append(f'| {task} | {item["members"]} | {item["test_margin_drop"]:+.4f} | '
                         f'{item["matched_margin_drop"]:+.4f} | {item["negation_selectivity"]:+.4f} | '
                         f'{item["rescue"]:+.4f} | {high if high is not None else "pending"} |')
        lines += ['','Negation selectivity is the paired difference between negated and positive margin drops, '
                  'after subtracting the same contrast for the matched control. Positive values indicate greater '
                  'relative effect on negated questions. Rescue is the reduction in absolute margin error after final-position patch-back.',
                  '', '| Concept | Calibration-selected graph | Calibration AUROC | Test AUROC | Test positives / negatives |',
                  '| --- | --- | ---: | ---: | --- |']
        for concept,item in concepts.items():
            heldout='insufficient cases' if item['heldout_auc'] is None else f'{item["heldout_auc"]:.3f}'
            lines.append(f'| {concept} | {item["graph"]} | {item["calibration_auc"]:.3f} | {heldout} | '
                         f'{item["test_positive"]} / {item["test_negative"]} |')
        lines += ['', 'AUROC 0.5 corresponds to chance ranking. Global AUROC can reflect dataset differences. '
                  'The causal heatmap uses within-dataset concept contrasts with at least two positive and two negative examples.',
                  '',f'[Raw causal tests]({name}/causal_tests.json) · [Concept selection]({name}/concept_discovery.json) · '
                  f'[New sample IDs and labels]({name}/cases.json) · [Controlled pairs]({name}/minimal_pairs.json)','']
        summary[name]=dict(graphs=data,concept_discovery=concepts)
        labels=list(data)
        x=np.arange(len(labels))
        fig,axes=plt.subplots(1,2,figsize=(13,4.5),constrained_layout=True)
        axes[0].bar(x-.18,[data[t]['group_local'] for t in labels],.36,label='Whole graph')
        axes[0].bar(x+.18,[data[t]['strongest_single'] for t in labels],.36,label='Strongest single member')
        axes[0].set(title='Group vs. individual effects',ylabel='Mean answer-margin drop')
        axes[0].legend()
        axes[1].bar(x-.18,[data[t]['negation_selectivity'] for t in labels],.36,label='Negation selectivity')
        axes[1].bar(x+.18,[data[t]['rescue'] for t in labels],.36,label='Final-position rescue')
        axes[1].set(title='Controlled causal checks',ylabel='Mean logit-margin change')
        axes[1].axhline(0,color='gray',linewidth=1)
        axes[1].legend()
        for ax in axes:
            ax.set_xticks(x,labels=labels,rotation=45,ha='right')
            ax.set_xlabel('Task used to discover the fixed graph')
        fig.suptitle(f'{name} | Does the graph have a specific causal role?')
        add_reading_guide(fig,[
            'Both X-axes: dataset whose original calibration examples defined the graph. New prompts are used here.',
            'Left Y-axis: answer margin before removal minus after removal, averaged over the same eight fresh task examples.',
            'Whole graph: remove every member together. Strongest single member: largest mean effect among all separate member removals.',
            'Right Y-axis: change in logit margin on controlled negation pairs. Negation selectivity subtracts matched-control effects.',
            'Final-position rescue: decrease in absolute margin error when restoring the graph’s clean final-position detector values.',
        ])
        fig.savefig(directory/'causal_validation.png',dpi=150)
        plt.close(fig)
        matrix=np.array([[np.nan if data[t]['concept_selectivity'][c] is None else data[t]['concept_selectivity'][c]
                         for c in CONCEPTS] for t in labels])
        limit=max(float(np.nanmax(np.abs(matrix))) if np.isfinite(matrix).any() else 0.,1e-8)
        fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True)
        image=ax.imshow(matrix,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.set_xticks(range(len(CONCEPTS)),labels=list(CONCEPTS))
        ax.set_yticks(range(len(labels)),labels=labels)
        ax.set(xlabel='Keyword-defined concept',ylabel='Graph discovery task',title=f'{name} | Concept-specific ablation effects')
        fig.colorbar(image,ax=ax,label='Excess margin drop for concept-positive examples')
        add_reading_guide(fig,[
            'X-axis: concept label assigned by fixed keyword rules. Y-axis: original task graph.',
            'Color: positive-minus-negative ablation cost, after subtracting three matched controls, averaged within eligible datasets.',
            'Red indicates larger relative removal cost on concept-positive examples. Blue indicates larger cost on concept-negative examples.',
            'Blank cells have insufficient positive or negative examples. These lexical labels require semantic follow-up.',
        ])
        fig.savefig(directory/'concept_selectivity.png',dpi=150)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(9,4),constrained_layout=True)
        concept_names=list(concepts)
        cal_values=[concepts[c]['calibration_auc'] for c in concept_names]
        test_values=[np.nan if concepts[c]['heldout_auc'] is None else concepts[c]['heldout_auc'] for c in concept_names]
        positions=np.arange(len(concept_names))
        ax.bar(positions-.18,cal_values,.36,label='Calibration')
        ax.bar(positions+.18,test_values,.36,label='Held-out')
        ax.axhline(.5,color='gray',linestyle='--',label='Chance ranking')
        ax.set_xticks(positions,labels=concept_names)
        ax.set(xlabel='Keyword-defined concept',ylabel='AUROC',ylim=(0,1),title=f'{name} | Can graph activity predict a concept?')
        ax.legend()
        add_reading_guide(fig,[
            'X-axis: concept label from a fixed keyword rule. Y-axis: AUROC of graph activation for that concept.',
            'Calibration: graph and score orientation selected using fresh training examples. Held-out: same choice evaluated on new test examples.',
            'Chance ranking: AUROC 0.5. Larger bars indicate better separation of concept-positive and concept-negative prompts.',
            'Activity uses absolute detector values normalized by calibration RMS and averaged equally across layers.',
        ])
        fig.savefig(directory/'concept_prediction.png',dpi=150)
        plt.close(fig)
        lines += [f'[Group, single-member and rescue figure]({name}/causal_validation.png) · '
                  f'[Concept selectivity heatmap]({name}/concept_selectivity.png) · '
                  f'[Concept prediction figure]({name}/concept_prediction.png)','']
        if (directory/'semantic_judge.json').exists():
            lines += [f'[Token lists and fixed-judge semantic ratings]({name}/semantic_judge.json)',
                      '',f'Groups with a High token rating while all individuals and the matched group lack a High rating: '
                      f'**{sum(row["lexical_emergence"] for row in data.values())}/{len(data)}**. '
                      'This is an exploratory contextual group criterion. Static reference-aligned member scores are pending.','']
    (root/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (root/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    render(parser.parse_args().root)

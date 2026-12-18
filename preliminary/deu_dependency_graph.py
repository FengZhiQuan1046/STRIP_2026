#!/usr/bin/env python3
"""Many-to-many Up/Down DEU dependency groups with joint-parent interventions."""

import sys as _npz_sys
from pathlib import Path as _NpzPath
_npz_repo = next(parent for parent in _NpzPath(__file__).resolve().parents
                 if (parent / 'core/npz_storage.py').is_file())
_npz_sys.path.insert(0, str(_npz_repo))
from core.npz_storage import npz_path, npz_glob

import argparse
from collections import defaultdict
from contextlib import ExitStack
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from deu_circuits import MODELS, TASKS, module_map, predict, save, spectrum, stats
from deu_circuit_semantics import tops

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'reference/NaNA_reproduce'))
from deu_plot_layout import add_reading_guide


SITES=('up_proj','down_proj')


def read(path):
    return json.loads(path.read_text())


def adaptive_candidates(salience, coverage=.90, cap=12):
    salience=np.asarray(salience,dtype=np.float64)
    order=np.argsort(-salience,kind='stable')
    total=salience.sum()
    if total<=0:
        return np.array([],dtype=int),dict(count=0,coverage=0.,capped=False)
    required=int(np.searchsorted(np.cumsum(salience[order]),coverage*total)+1)
    count=min(len(order),cap,max(2,required))
    ids=order[:count]
    return ids,dict(count=count,coverage=float(salience[ids].sum()/total),
                   capped=required>cap,required_for_coverage=required)


def components(edges):
    neighbors=defaultdict(set)
    for source,target in edges:
        neighbors[source].add(target)
        neighbors[target].add(source)
    groups=[]
    unseen=set(neighbors)
    while unseen:
        todo=[min(unseen)]
        found=set()
        while todo:
            node=todo.pop()
            if node in found:
                continue
            found.add(node)
            todo.extend(neighbors[node]-found)
        unseen-=found
        groups.append(sorted(found))
    return sorted(groups,key=lambda group:(-len({node[0] for node in group}),-len(group),group))


@torch.inference_mode()
def measure(model,modules,factors,cases,removed,targets):
    result={}
    by_site=defaultdict(list)
    for node in targets:
        by_site[node[:2]].append(node)
    with ExitStack() as stack:
        for key,nodes in by_site.items():
            right=torch.stack([factors[node][1] for node in nodes])
            def record(_module,inputs,nodes=nodes,right=right):
                coefficients=(inputs[0][:,-1].float()@right.T).cpu().numpy()
                result.update({node:coefficients[:,i] for i,node in enumerate(nodes)})
            stack.callback(modules[key].register_forward_pre_hook(record).remove)
        logits,_=predict(model,modules,factors,cases,('drop',removed),batch_size=len(cases))
    return logits,np.stack([result[node] for node in targets],axis=-1)


def report(root):
    adaptive=(root/'adaptive.json').exists()
    lines=['# '+('Adaptive task-conditioned MLP DEU graph' if adaptive else 'Many-to-many MLP DEU dependency groups'),'',
           ('Candidate counts adapt to each task and projection. The smallest prefix covering 90% of absolute mean calibration salience is used, '
            'with a minimum of two for source controls and a compute cap of 12 per projection. Achieved coverage and cap hits are saved. '
            if adaptive else 'Each layer has up to three Up and three Down candidates per task, selected on the original training split. ') +
           'All candidate source–target pairs in adjacent layers are measured by all-position single-source ablation. '
           'Attention and gate projections execute normally.','',
           'For each target, edge strength is mean absolute detector change divided by its clean RMS. '
           'A calibration edge requires strength above 1%, excess above same-projection alternative sources above 1%, '
           'and positive excess on at least 75% of four calibration prompts. '
           'Weakly connected components of calibration edges define groups. They allow branching, merging, '
           'multiple members per layer, overlapping task groups, and paths that span only part of the network.','',
           'Held-out edge support uses the same rule on four evaluation prompts. '
           'Groups and parent sets are fixed before held-out evaluation. Joint-parent residual is the joint detector '
           'change minus the sum of individual parent changes on the same prompts. '
           'RMS-normalized absolute residuals measure departures from additive effects.','',
           'Components without an edge remain outside groups. Their absence from a group requires further pruning validation.','']
    for name in MODELS:
        directory=root/name
        path=directory/'tasks.json'
        if not path.exists():
            continue
        data=read(path)
        lines += [f'## {name}','',
                  '| Task | Groups | Largest group nodes / layers | Held-out supported / selected edges | Multi-parent targets |',
                  '| --- | ---: | --- | ---: | ---: |']
        for task,item in data.items():
            groups=item['groups']
            largest=groups[0] if groups else []
            lines.append(f'| {task} | {len(groups)} | {len(largest)} / {len({node[0] for node in largest})} | '
                         f'{sum(edge["heldout_pass"] for edge in item["selected_edges"])} / {len(item["selected_edges"])} | '
                         f'{len(item["parent_sets"])} |')
        if adaptive:
            lines += ['', '| Task | Candidate / selected nodes | Candidate layers at cap | Test drop KL | Test retain-only KL | Test accuracy full / retained |',
                      '| --- | ---: | ---: | ---: | ---: | --- |']
            for task,item in data.items():
                graph=item['task_graph']
                candidate_counts=item['candidate_diagnostics']
                lines.append(f'| {task} | {sum(v["count"] for v in candidate_counts.values())} / {len(graph["nodes"])} | '
                             f'{sum(v["capped"] for v in candidate_counts.values())} | '
                             f'{np.mean(graph["removed"]["kl"]):.4g} | {np.mean(graph["retained"]["kl"]):.4g} | '
                             f'{np.mean(graph["retained"]["baseline_correct"]):.1%} / {np.mean(graph["retained"]["correct"]):.1%} |')
            lines += ['', 'Task graphs retain calibration-connected components that contain an output-sensitive anchor. '
                      'An anchor has a positive mean single-removal answer-margin drop above 0.1, on at least 75% of calibration prompts. '
                      'Isolated anchors are retained too. Retain-only ablation applies to Up/Down only. '
                      'Held-out fidelity measures how much behavior the selected graph captures. Candidate caps limit completeness.']
        lines += ['',f'[Raw groups and interventions]({name}/tasks.json)','']
        fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
        tasks=list(data)
        for task in tasks:
            counts=np.zeros(read(directory/'metadata.json')['layers'])
            for group in data[task]['groups']:
                for node in group:
                    counts[node[0]]+=1
            axes[0].plot(counts,label=task)
        axes[0].set(xlabel='Layer ID',ylabel='Grouped DEUs',title='Multiple members per layer')
        axes[0].legend(fontsize=7,ncols=2)
        axes[1].bar(tasks,[len(data[task]['parent_sets']) for task in tasks])
        axes[1].set(xlabel='Task',ylabel='Targets with multiple parents',title='Converging dependencies')
        axes[1].tick_params(axis='x',rotation=45)
        fig.suptitle(f'{name} | Many-to-many Up/Down groups')
        add_reading_guide(fig,[
            'Left X-axis: layer ID. Y-axis: number of candidates assigned to calibration-connected groups.',
            'Left legend: each line names the reasoning dataset used to discover its groups.',
            'Right bars: number of selected downstream targets with at least two upstream parents per task.',
            'Group membership uses calibration data. Held-out edge support is reported in the Markdown table.',
        ])
        fig.savefig(directory/'groups.png',dpi=150)
        plt.close(fig)
        lines.append(f'[Group structure figure]({name}/groups.png)')
    (root/'report.md').write_text('\n'.join(lines)+'\n')


@torch.inference_mode()
def run(args):
    if args.adaptive:
        save(args.out/'adaptive.json',dict(coverage=.9,cap=args.candidate_cap,anchor_margin=.1))
    source=args.source/args.model
    out=args.out/args.model
    out.mkdir(parents=True,exist_ok=True)
    cases=read(source/'cases.json')
    meta=read(source/'status.json')
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    model_id='Qwen/'+args.model
    tokenizer=AutoTokenizer.from_pretrained(model_id,revision=meta['revision'],cache_dir=args.cache,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(model_id,revision=meta['revision'],cache_dir=args.cache,
                local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    modules=module_map(model,SITES)
    layers=len(model.model.layers)
    save(out/'metadata.json',dict(model=model_id,revision=meta['revision'],layers=layers,
                                  candidates_per_projection='adaptive' if args.adaptive else 3,source=str(source),sites=SITES))
    save(out/'cases.json',cases)
    frontiers={task:defaultdict(list) for task in TASKS}
    factors={}
    diagnostics={task:{} for task in TASKS}
    fit=[case for case in cases if case['split']=='fit']
    for key,module in modules.items():
        layer,site=key
        with np.load(npz_path(source/'screen'/f'{layer:02d}_{site}.npz')) as a:
            proxy=a['margin_proxy']
        selected=set()
        for task in TASKS:
            indices=[i for i,c in enumerate(fit) if c['task']==task]
            salience=np.abs(proxy[indices].mean(axis=0))
            if args.adaptive:
                ids,info=adaptive_candidates(salience,cap=args.candidate_cap)
                diagnostics[task][f'{layer:02d}_{site}']=info
            else:
                ids=np.argsort(-salience,kind='stable')[:3]
            nodes=[(*key,int(i)) for i in ids]
            frontiers[task][layer].extend(nodes)
            selected.update(ids.tolist())
        u,right,_,_=spectrum(module.weight)
        for i in selected:
            factors[(*key,i)]=(u[:,i].clone(),right[i].clone())
    tasks=read(out/'tasks.json') if (out/'tasks.json').exists() else {}
    for task in TASKS:
        if task in tasks:
            continue
        cal=[c for c in cases if c['task']==task and c['split']=='fit'][:4]
        test=[c for c in cases if c['task']==task and c['split']=='eval'][:4]
        contexts=cal+test
        pairs=[]
        chosen=[]
        anchors=[]
        node_effects=[]
        rawdir=out/'edges'/task
        rawdir.mkdir(parents=True,exist_ok=True)
        for layer in range(layers-1):
            sources=frontiers[task][layer]
            targets=frontiers[task][layer+1]
            clean_logits,baseline=measure(model,modules,factors,contexts,[],targets)
            outcomes=[measure(model,modules,factors,contexts,[node],targets) for node in sources]
            changed=np.stack([entry[1] for entry in outcomes])
            if args.adaptive:
                for node,(logits,_) in zip(sources,outcomes):
                    values=stats(clean_logits[:4],logits[:4],cal)
                    drops=np.array(values['margin_drop'])
                    node_effects.append(dict(node=node,calibration=values))
                    if drops.mean()>.1 and (drops>0).mean()>=.75:
                        anchors.append(node)
            delta=changed-baseline
            np.savez_compressed(npz_path(rawdir/f'{layer:02d}.npz'),baseline=baseline,ablated=changed,
                                source_components=np.array([n[2] for n in sources]),
                                target_components=np.array([n[2] for n in targets]))
            accepted=[]
            for i,node in enumerate(sources):
                alternatives=[k for k,n in enumerate(sources) if n[1]==node[1] and k!=i]
                excess=np.abs(delta[i])-np.abs(delta[alternatives]).mean(axis=0)
                rms=np.maximum(np.sqrt((baseline[:4]**2).mean(axis=0)),1e-8)
                rms_test=np.maximum(np.sqrt((baseline[4:]**2).mean(axis=0)),1e-8)
                train_pass=(np.abs(delta[i,:4]).mean(axis=0)/rms>.01)&(
                    excess[:4].mean(axis=0)/rms>.01)&((excess[:4]>0).mean(axis=0)>=.75)
                test_pass=(np.abs(delta[i,4:]).mean(axis=0)/rms_test>.01)&(
                    excess[4:].mean(axis=0)/rms_test>.01)&((excess[4:]>0).mean(axis=0)>=.75)
                for j in np.flatnonzero(train_pass):
                    edge=dict(source=node,target=targets[j],heldout_pass=bool(test_pass[j]),
                              calibration_strength=float(np.abs(delta[i,:4,j]).mean()/rms[j]))
                    chosen.append(edge)
                    accepted.append((i,int(j)))
                    pairs.append((node,targets[j]))
            parents=defaultdict(list)
            for i,j in accepted:
                parents[j].append(i)
            for j,ids in parents.items():
                if len(ids)<2:
                    continue
                nodes=[sources[i] for i in ids]
                _,joint=measure(model,modules,factors,contexts,nodes,[targets[j]])
                residual=joint[:,0]-baseline[:,j]-delta[ids,:,j].sum(axis=0)
                parent_record=dict(target=targets[j],parents=nodes,baseline=baseline[:,j].tolist(),
                                   individual_delta=delta[ids,:,j].tolist(),joint=joint[:,0].tolist(),
                                   residual=residual.tolist())
                # Save parent tests separately as soon as each layer completes.
                parent_path=rawdir/f'parents_{layer:02d}.json'
                existing=read(parent_path) if parent_path.exists() else []
                existing.append(parent_record)
                save(parent_path,existing)
            print(f'{args.model}/{task}: layer {layer} → {layer+1}',flush=True)
        groups=components(pairs)
        task_graph=None
        if args.adaptive:
            last=frontiers[task][layers-1]
            clean_cal,_=predict(model,modules,factors,cal,('drop',[]))
            for node in last:
                logits,_=predict(model,modules,factors,cal,('drop',[node]))
                values=stats(clean_cal,logits,cal)
                drops=np.array(values['margin_drop'])
                node_effects.append(dict(node=node,calibration=values))
                if drops.mean()>.1 and (drops>0).mean()>=.75:
                    anchors.append(node)
            anchor_set=set(anchors)
            groups=[group for group in groups if anchor_set.intersection(group)]
            assigned={node for group in groups for node in group}
            groups.extend([[node] for node in anchors if node not in assigned])
            nodes=sorted({node for group in groups for node in group})
            graph_test=[c for c in cases if c['task']==task and c['split']=='eval']
            original,_=predict(model,modules,factors,graph_test,('drop',[]))
            removed,_=predict(model,modules,factors,graph_test,('drop',nodes))
            retained,_=predict(model,modules,factors,graph_test,('keep',nodes))
            task_graph=dict(nodes=nodes,anchors=anchors,node_effects=node_effects,
                            test_case_ids=[c['id'] for c in graph_test],
                            removed=stats(original,removed,graph_test),
                            retained=stats(original,retained,graph_test))
        clean,_=predict(model,modules,factors,test,('drop',[]))
        interventions=[]
        for group in groups:
            changed,_=predict(model,modules,factors,test,('drop',group))
            effect=(clean-changed).mean(0)
            interventions.append(dict(nodes=group,metrics=stats(clean,changed,test),
                                      causal_vocabulary=tops(tokenizer,effect)))
        parent_sets=[item for path in sorted(rawdir.glob('parents_*.json')) for item in read(path)]
        tasks[task]=dict(groups=groups,selected_edges=chosen,parent_sets=parent_sets,
                         task_graph=task_graph,candidate_diagnostics=diagnostics[task],
                         group_interventions=interventions,
                         calibration_case_ids=[c['id'] for c in cal],test_case_ids=[c['id'] for c in test],
                         frontiers={k:v for k,v in frontiers[task].items()})
        save(out/'tasks.json',tasks)
        report(args.out)
    save(out/'status.json',dict(state='complete'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=MODELS)
    parser.add_argument('--source',type=Path,default=Path('preliminary/results/20261207_033628_reasoning_deu_circuits_up_down'))
    parser.add_argument('--out',type=Path,default=Path('preliminary/results/20261207_150455_reasoning_deu_graph_up_down'))
    parser.add_argument('--cache',type=Path,default=Path('/workspace/P78123011/cache'))
    parser.add_argument('--report-only',action='store_true')
    parser.add_argument('--adaptive',action='store_true')
    parser.add_argument('--candidate-cap',type=int,default=12)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.report_only:
        report(args.out)
    else:
        run(args)

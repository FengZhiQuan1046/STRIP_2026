#!/usr/bin/env python3
"""Held-out semantic selectivity and causal tests for adaptive Up/Down graphs."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'reference/NaNA_reproduce'))
from core.npz_storage import npz_path
from deu_circuits import TASKS, MODELS, module_map, predict, save, spectrum, stats
from deu_circuit_semantics import tops, judge
from methods.stripv3.stripv3_data import get_rows, tokenize

CONCEPTS={
    'negation':r'\b(not|never|except|least|false|incorrect|cannot|without)\b',
    'quantity':r'\b(more|less|most|fewest|many|amount|number|increase|decrease)\b|\d',
    'time':r'\b(before|after|first|last|next|then|during|later|earlier)\b',
    'physical':r'\b(heat|cold|water|force|energy|metal|light|weight|temperature|gravity|motion)\b',
    'social':r'\b(feel|felt|want|wanted|friend|help|happy|sad|angry|person|people|relationship)\b',
}


def read(path):
    return json.loads(path.read_text())


def fresh_cases(tokenizer,graph_root,count):
    rng=np.random.default_rng(1931)
    excluded={row['id'] for row in read(graph_root/'cases.json')}
    result=[]
    for task,length in TASKS.items():
        settings=SimpleNamespace(dataset_name=task,train_file=str(ROOT/'data/stripv3'/task/'train.jsonl'),
                                 validation_file=str(ROOT/'data/stripv3'/task/'eval.jsonl'))
        for split,role in (('calibration','fit'),('test','eval')):
            rows=[]
            for row in get_rows(settings,role):
                labels=['yes','no'] if task=='boolq' else list(dict.fromkeys(re.findall(r'^([A-E]):',row['prompt'],re.M)))
                if row['id'] not in excluded and row['response'].strip() in labels and len(labels)>=2:
                    rows.append((row,labels))
            ids=rng.choice(len(rows),count,replace=False)
            selected=[rows[i][0] for i in ids]
            for index,encoded in zip(ids,tokenize(selected,tokenizer,length,32)):
                row,labels=rows[index]
                option_ids=[tokenizer.encode(label,add_special_tokens=False) for label in labels]
                if any(len(item)!=1 for item in option_ids):
                    raise ValueError((task,labels))
                result.append(dict(**row,task=task,split=split,
                    input_ids=encoded['input_ids'][:encoded['prompt_length']].tolist(),
                    option_ids=[item[0] for item in option_ids],target=labels.index(row['response'].strip()),
                    concepts={name:bool(re.search(pattern,row['prompt'],re.I)) for name,pattern in CONCEPTS.items()}))
    return result


def minimal_pairs(tokenizer):
    # Fully specified positive and negated questions with known opposite answers.
    items=[
        ('a mammal','dolphin','salmon'),('a bird','sparrow','lizard'),
        ('a metal','copper','wood'),('a liquid at room temperature','water','iron'),
        ('a planet','Mars','the Sun'),('an even number','8','7'),
        ('a fruit','apple','carrot'),('a source of light','the Sun','a stone'),
        ('a living organism','oak tree','granite'),('a gas at room temperature','oxygen','copper'),
        ('a primary color in additive RGB','red','yellow'),('a multiple of three','9','10'),
    ]
    out=[]
    for pair,(category,positive,negative) in enumerate(items):
        for negated in (False,True):
            for swapped in (False,True):
                choices=[positive,negative]
                if swapped:
                    choices.reverse()
                desired=negative if negated else positive
                prompt=f'Which option is {"not " if negated else ""}{category}?\nA: {choices[0]}\nB: {choices[1]}\nAnswer:'
                out.append(dict(id=f'minimal_{pair}_{int(negated)}_{int(swapped)}',pair=pair,
                    negated=negated,swapped=swapped,task='controlled_negation',split='test',prompt=prompt,
                    input_ids=tokenizer.encode(prompt,add_special_tokens=False),
                    option_ids=[tokenizer.encode(label,add_special_tokens=False)[0] for label in ('A','B')],
                    target=choices.index(desired)))
    return out


def controls_for(graphs,modules,seed):
    rng=np.random.default_rng(seed)
    union={node for group in graphs.values() for node in group}
    controls={}
    for task,group in graphs.items():
        by_site=defaultdict(list)
        for node in group:
            by_site[node[:2]].append(node)
        selected=[]
        for key,nodes in by_site.items():
            available=[i for i in range(min(modules[key].weight.shape)) if (*key,i) not in union]
            if len(available)<len(nodes):
                raise RuntimeError('Insufficient nonmember controls')
            selected.extend([(*key,int(i)) for i in rng.choice(available,len(nodes),replace=False)])
        controls[task]=selected
    return controls


def get_factors(modules,nodes,device):
    grouped=defaultdict(set)
    for node in nodes:
        grouped[node[:2]].add(node[2])
    factors={}
    for key,indices in grouped.items():
        u,right,_,_=spectrum(modules[key].weight)
        for i in indices:
            factors[(*key,i)]=(u[:,i].clone(),right[i].clone())
    return factors


@torch.inference_mode()
def record_detectors(model,modules,factors,cases,nodes,batch_size=4):
    grouped=defaultdict(list)
    for node in nodes:
        grouped[node[:2]].append(node)
    values=defaultdict(list)
    with ExitStack() as stack:
        for key,members in grouped.items():
            right=torch.stack([factors[node][1] for node in members])
            def capture(_module,inputs,members=members,right=right):
                detector=(inputs[0][:,-1].float()@right.T).cpu().numpy()
                for i,node in enumerate(members):
                    values[node].extend(detector[:,i].tolist())
            stack.callback(modules[key].register_forward_pre_hook(capture).remove)
        logits,_=predict(model,modules,factors,cases,('drop',[]),batch_size)
    return logits,np.array([values[node] for node in nodes],dtype=np.float32).T


def auc(labels,scores):
    a=np.asarray(scores)[labels]
    b=np.asarray(scores)[~labels]
    if min(len(a),len(b))<4:
        return None
    return float(((a[:,None]>b[None,:])+.5*(a[:,None]==b[None,:])).mean())


def graph_activity(detectors,nodes,graphs,calibration):
    index={node:i for i,node in enumerate(nodes)}
    rms=np.maximum(np.sqrt((detectors[calibration]**2).mean(0)),1e-8)
    normalized=np.abs(detectors)/rms
    scores=[]
    for graph in graphs.values():
        layers=defaultdict(list)
        for node in graph:
            layers[node[0]].append(index[node])
        scores.append(np.stack([normalized[:,ids].mean(1) for ids in layers.values()]).mean(0))
    return np.stack(scores,axis=1),rms


@torch.inference_mode()
def patch_last(model,modules,factors,cases,group):
    """Restore clean final-position detector values while ablating the group at all positions."""
    keys=defaultdict(list)
    for node in group:
        keys[node[:2]].append(node)
    all_logits=[]
    for start in range(0,len(cases),4):
        batch=cases[start:start+4]
        clean={}
        with ExitStack() as stack:
            for key,nodes in keys.items():
                right=torch.stack([factors[node][1] for node in nodes])
                def capture(_module,inputs,key=key,right=right):
                    clean[key]=inputs[0][:,-1].float()@right.T
                stack.callback(modules[key].register_forward_pre_hook(capture).remove)
            predict(model,modules,factors,batch,('drop',[]),4)
        with ExitStack() as stack:
            for key,nodes in keys.items():
                left=torch.stack([factors[node][0] for node in nodes],dim=1)
                right=torch.stack([factors[node][1] for node in nodes])
                def intervene(_module,inputs,output,key=key,left=left,right=right):
                    changed=output.float()-(inputs[0].float()@right.T)@left.T
                    changed[:,-1]+=clean[key]@left.T
                    return changed.to(output.dtype)
                stack.callback(modules[key].register_forward_hook(intervene).remove)
            logits,_=predict(model,modules,factors,batch,('drop',[]),4)
            all_logits.append(logits)
    return torch.cat(all_logits)


@torch.inference_mode()
def run(args):
    source=args.graph_root/args.model
    output=args.out/args.model
    output.mkdir(parents=True,exist_ok=True)
    meta=read(source/'metadata.json')
    repository='Qwen/'+args.model
    tokenizer=AutoTokenizer.from_pretrained(repository,revision=meta['revision'],cache_dir=args.cache,local_files_only=True)
    cases=fresh_cases(tokenizer,source,args.samples)
    pairs=minimal_pairs(tokenizer)
    save(output/'cases.json',cases)
    save(output/'minimal_pairs.json',pairs)
    original_ids={row['id'] for row in read(source/'cases.json')}
    calibration_ids={row['id'] for row in cases if row['split']=='calibration'}
    test_ids={row['id'] for row in cases if row['split']=='test'}
    if calibration_ids & test_ids or original_ids & (calibration_ids | test_ids):
        raise ValueError('Graph discovery, new calibration, and test examples must be disjoint')
    model=AutoModelForCausalLM.from_pretrained(repository,revision=meta['revision'],cache_dir=args.cache,
         local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    model.requires_grad_(False)
    modules=module_map(model,('up_proj','down_proj'))
    graphs={task:[tuple(node) for node in item['task_graph']['nodes']] for task,item in read(source/'tasks.json').items()}
    controls=[controls_for(graphs,modules,seed) for seed in (318,319,320)]
    union=sorted(set(node for group in [*graphs.values(),*(g for c in controls for g in c.values())] for node in group))
    factors=get_factors(modules,union,model.device)
    observed=sorted(set(node for group in graphs.values() for node in group))
    clean,detectors=record_detectors(model,modules,factors,cases,observed)
    cal=np.array([c['split']=='calibration' for c in cases])
    activity,rms=graph_activity(detectors,observed,graphs,cal)
    np.savez_compressed(npz_path(output/'activation.npz'),detectors=detectors,graph_activity=activity,rms=rms)
    save(output/'activation_axes.json',dict(nodes=observed,graphs=list(graphs),case_axis='cases.json'))
    # Rank graphs/concept orientation only on fresh calibration data.
    concept_discovery={}
    for concept in CONCEPTS:
        labels=np.array([c['concepts'][concept] for c in cases])
        candidates=[]
        for i,task in enumerate(graphs):
            value=auc(labels[cal],activity[cal,i])
            if value is not None:
                candidates.append((abs(value-.5),task,i,value>=.5))
        if candidates:
            _,task,i,positive=max(candidates)
            score=activity[:,i]*(1 if positive else -1)
            concept_discovery[concept]=dict(graph=task,orientation=1 if positive else -1,
                calibration_auc=auc(labels[cal],score[cal]),heldout_auc=auc(labels[~cal],score[~cal]),
                test_positive=int(labels[~cal].sum()),test_negative=int((~labels[~cal]).sum()))
    save(output/'concept_discovery.json',concept_discovery)
    tests=[c for c in cases if c['split']=='test']
    baseline=clean[~cal]
    minimal_clean,_=predict(model,modules,factors,pairs,('drop',[]))
    data={}; vocabulary={}
    for task,group in graphs.items():
        changed,_=predict(model,modules,factors,tests,('drop',group))
        metrics=stats(baseline,changed,tests)
        references=[]
        for reference in controls:
            logits,_=predict(model,modules,factors,tests,('drop',reference[task]))
            references.append(stats(baseline,logits,tests))
        local_ids=[i for i,c in enumerate(tests) if c['task']==task][:8]
        local=[tests[i] for i in local_ids]
        local_clean=baseline[local_ids]
        local_changed=changed[local_ids]
        members=[]
        lexical_members=[]
        # Every member is measured on the same eight independent task examples.
        for node in group:
            logits,_=predict(model,modules,factors,local,('drop',[node]))
            one=stats(local_clean,logits,local)
            members.append(dict(node=node,metrics=one))
            lexical_members.append(dict(node=node,native=None,contextual=tops(tokenizer,(local_clean-logits).mean(0))))
        best=int(np.argmax([np.mean(row['metrics']['margin_drop']) for row in members]))
        strongest=members[best]['node']
        minimal_group,_=predict(model,modules,factors,pairs,('drop',group))
        minimal_single,_=predict(model,modules,factors,pairs,('drop',[strongest]))
        minimal_control,_=predict(model,modules,factors,pairs,('drop',controls[0][task]))
        restored=patch_last(model,modules,factors,pairs,group)
        other_restore=patch_last(model,modules,factors,pairs,controls[0][task])
        selected_local_control,_=predict(model,modules,factors,local,('drop',controls[0][task]))
        vocabulary[task]=dict(group=tops(tokenizer,(local_clean-local_changed).mean(0)),
            control=tops(tokenizer,(local_clean-selected_local_control).mean(0)),singletons=lexical_members)
        data[task]=dict(nodes=group,controls=[c[task] for c in controls],
            all_test_metrics=metrics,matched_metrics=references,
            singleton_case_ids=[c['id'] for c in local],singletons=members,strongest=strongest,
            minimal=dict(group=stats(minimal_clean,minimal_group,pairs),
                         strongest=stats(minimal_clean,minimal_single,pairs),
                         control=stats(minimal_clean,minimal_control,pairs),
                         group_patch_last=stats(minimal_clean,restored,pairs),
                         control_patch_last=stats(minimal_clean,other_restore,pairs)))
        save(output/'causal_tests.json',data)
        save(output/'vocabulary.json',vocabulary)
        print(f'{args.model}/{task}: all members, selectivity, minimal pairs and patch-back complete',flush=True)
    save(output/'metadata.json',dict(model=repository,revision=meta['revision'],samples_per_task_split=args.samples,
         source=str(source),concept_rules=CONCEPTS,controls_seeds=[318,319,320],
         patch='Restore clean final-position detector coefficients while removing graph contributions at every position',
         semantic_judge='Local Qwen3-4B with fixed rubric. Four-B self-evaluation is exploratory.'))
    save(output/'status.json',dict(state='causal_complete'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',choices=MODELS)
    parser.add_argument('--graph-root',type=Path,default=ROOT/'preliminary/results/20261207_151925_reasoning_deu_graph_adaptive')
    parser.add_argument('--out',type=Path,default=ROOT/'preliminary/results/20261207_201758_graph_interpretability')
    parser.add_argument('--cache',type=Path,default=ROOT.parent/'cache')
    parser.add_argument('--samples',type=int,default=32)
    parser.add_argument('--judge-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    if args.judge_only:
        revision=read(args.graph_root/MODELS[0]/'metadata.json')['revision']
        tokenizer=AutoTokenizer.from_pretrained('Qwen/'+MODELS[0],revision=revision,cache_dir=args.cache,local_files_only=True)
        model=AutoModelForCausalLM.from_pretrained('Qwen/'+MODELS[0],revision=revision,cache_dir=args.cache,
             local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
        for name in MODELS:
            judge(model,tokenizer,args.out/name)
            save(args.out/name/'status.json',dict(state='complete'))
    else:
        run(args)


if __name__=='__main__':
    main()

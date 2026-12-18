#!/usr/bin/env python3
"""Collect native and causal token lists, and score them with a fixed local judge."""

import sys as _npz_sys
from pathlib import Path as _NpzPath
_npz_repo = next(parent for parent in _NpzPath(__file__).resolve().parents
                 if (parent / 'core/npz_storage.py').is_file())
_npz_sys.path.insert(0, str(_npz_repo))
from core.npz_storage import npz_path, npz_glob

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from deu_circuits import MODELS, ROOT, batch_inputs, chunks, forward, module_map, predict, save, spectrum, stats


def read(path):
    return json.loads(path.read_text())


def tops(tokenizer,values,k=20):
    output={}
    for label,sign in [('positive',1),('negative',-1)]:
        indices=torch.topk(sign*values,k).indices.tolist()
        output[label]=[dict(id=i,token=tokenizer.decode([i]),score=float(values[i])) for i in indices]
    return output


class DetectorCaptured(Exception):
    pass


def probe_many(model,modules,factors,cases,removed,target_groups,early_stop=False):
    values={}
    handles=[]
    try:
        for targets in target_groups:
            key=targets[0][:2]
            right=torch.stack([factors[target][1] for target in targets])
            def record(_module,inputs,key=key,right=right):
                values[key]=(inputs[0][:,-1].float()@right.T).T.cpu().numpy()
                if early_stop:
                    raise DetectorCaptured
            handles.append(modules[key].register_forward_pre_hook(record))
        try:
            predict(model,modules,factors,cases,('drop',removed),batch_size=len(cases))
        except DetectorCaptured:
            if not early_stop:
                raise
    finally:
        for handle in handles:
            handle.remove()
    return values


def causal_refit(model,modules,factors,calibration,evaluation,frontier):
    """Select full-depth edges by measured calibration interventions, then test on held-out rows."""
    def matrices(cases):
        raw=[]
        baseline=probe_many(model,modules,factors,cases,[],frontier[1:])
        for sources,targets in zip(frontier,frontier[1:]):
            key=targets[0][:2]
            clean=baseline[key]
            changed=np.stack([probe_many(model,modules,factors,cases,[source],[targets],early_stop=True)[key]
                              for source in sources])
            raw.append((clean,changed))
        return raw
    training=matrices(calibration)
    scores=np.zeros(len(frontier[0]))
    back=[]
    for clean,changed in training:
        scale=np.maximum(np.sqrt(np.mean(clean**2,axis=1)),1e-8)
        weight=np.log1p(np.abs(changed-clean).mean(axis=-1)/scale)
        proposals=scores[:,None]+weight
        back.append(proposals.argmax(axis=0))
        scores=proposals.max(axis=0)
    chosen=[int(scores.argmax())]
    for previous in reversed(back):
        chosen.append(int(previous[chosen[-1]]))
    chosen.reverse()
    path=[nodes[i] for nodes,i in zip(frontier,chosen)]
    # Reuse the same local two-node alternatives as matched held-out edge controls.
    heldout=matrices(evaluation)
    edges=[]
    for k,(clean,changed) in enumerate(heldout):
        src,dst=chosen[k:k+2]
        edges.append(dict(source=path[k],target=path[k+1],control=frontier[k][1-src],
                          baseline=clean[dst].tolist(),ablated=changed[src,dst].tolist(),
                          control_ablated=changed[1-src,dst].tolist()))
    return dict(path=path,edges=edges,frontier=frontier,train_case_ids=[c['id'] for c in calibration],
                eval_case_ids=[c['id'] for c in evaluation],
                calibration_edges=[dict(baseline=before.tolist(),ablated=after.tolist()) for before,after in training])


@torch.inference_mode()
def collect(model,tokenizer,folder):
    paths={task:[tuple(n) for n in path] for task,path in read(folder/'paths.json').items()}
    all_cases=read(folder/'cases.json')
    cases=[case for case in all_cases if case['split']=='eval']
    fit=[case for case in all_cases if case['split']=='fit']
    sites=tuple(dict.fromkeys(item['module'] for item in read(folder/'inventory.json')))
    modules=module_map(model, sites)
    nodes=defaultdict(set)
    union=set(node for path in paths.values() for node in path)
    for node in union:
        nodes[node[:2]].add(node)
    controls={}
    for task,path in paths.items():
        matched=read(folder/'causal.json')[task]['matched_groups']
        controls[task]=[tuple(n) for n in matched[0]['nodes']]
        for node in controls[task]:
            nodes[node[:2]].add(node)
    frontiers={}
    for task,path in paths.items():
        select=np.array([case['task']==task for case in fit])
        frontier=[]
        for layer,site,component in path:
            with np.load(npz_path(folder/'screen'/f'{layer:02d}_{site}.npz')) as raw:
                salience=np.abs(raw['margin_proxy'][select].mean(axis=0))
            salience[component]=-1
            other=(layer,site,int(salience.argmax()))
            nodes[layer,site].add(other)
            frontier.append([(layer,site,component),other])
        frontiers[task]=frontier
    factors={}
    native={}
    head=model.get_output_embeddings().weight
    for key,members in nodes.items():
        u,right,_,_=spectrum(modules[key].weight)
        for node in members:
            i=node[-1]
            factors[node]=(u[:,i].clone(),right[i].clone())
            if key[1] in ('o_proj','down_proj'):
                native[node]=tops(tokenizer,head.float()@u[:,i])
    out={}
    refits={}
    all_clean,_=predict(model,modules,factors,cases,('drop',[]))
    for task,path in paths.items():
        local=[c for c in cases if c['task']==task]
        clean,_=predict(model,modules,factors,local,('drop',[]))
        cal=[case for case in fit if case['task']==task]
        refit=causal_refit(model,modules,factors,cal[:3],local[:4],frontiers[task])
        path=refit['path']
        # The alternate path chooses the other member at each identical projection site.
        matched=[nodes[1-nodes.index(node)] for nodes,node in zip(frontiers[task],path)]
        control,_=predict(model,modules,factors,local,('drop',matched))
        other_cases=[c for c in cases if c['task']!=task]
        other_rows=[i for i,c in enumerate(cases) if c['task']!=task]
        changed,_=predict(model,modules,factors,cases,('drop',path))
        own_rows=[i for i,c in enumerate(cases) if c['task']==task]
        group=changed[own_rows]
        refit['other_task_metrics']=stats(all_clean[other_rows],changed[other_rows],other_cases)
        refit['other_tasks']=[c['task'] for c in other_cases]
        refit.update(group_metrics=stats(clean,group,local),control_metrics=stats(clean,control,local),
                     alternate_path=matched)
        refits[task]=refit
        entries=[]
        for node in path:
            logits,_=predict(model,modules,factors,local,('drop',[node]))
            entries.append(dict(node=node,native=native.get(node),metrics=stats(clean,logits,local),
                                contextual=tops(tokenizer,(clean-logits).mean(0))))
        out[task]=dict(group=tops(tokenizer,(clean-group).mean(0)),control=tops(tokenizer,(clean-control).mean(0)),
                       singletons=entries)
        print(f'{folder.name}: {task} lexical candidates ready',flush=True)
    union={node for item in refits.values() for node in item['path']}
    rng=np.random.default_rng(791)
    ungrouped_tables=[]
    for seed in range(5):
        selected=[]
        # Draw from the unscreened pool as well as the unassigned shortlist at matched sites.
        for key in sorted({node[:2] for node in union}):
            rank=min(modules[key].weight.shape)
            k=sum(node[:2]==key for node in union)
            available=np.array([i for i in range(rank) if (*key,i) not in union])
            members=[(*key,int(i)) for i in rng.choice(available,k,replace=False)]
            selected.extend(members)
        ungrouped_tables.append(selected)
    extra=defaultdict(set)
    for group in ungrouped_tables:
        for node in group:
            if node not in factors:
                extra[node[:2]].add(node)
    for key,members in extra.items():
        u,right,_,_=spectrum(modules[key].weight)
        for node in members:
            i=node[-1]
            factors[node]=(u[:,i].clone(),right[i].clone())
    unassigned=[]
    for group in ungrouped_tables:
        logits,_=predict(model,modules,factors,cases,('drop',group))
        unassigned.append(dict(nodes=group,metrics=stats(all_clean,logits,cases)))
    retained,_=predict(model,modules,factors,cases,('keep',sorted(union)))
    save(folder/'unassigned_refit.json',dict(group_members=len(union),
         total_deus=sum(min(m.weight.shape) for m in modules.values()),
         remove_all_unassigned=stats(all_clean,retained,cases)))
    save(folder/'causal_refit.json',refits)
    save(folder/'vocabulary.json',out)
    save(folder/'unassigned_matched.json',unassigned)


RUBRIC = (
 'Rate whether the token list expresses a single coherent meaning. Treat tokens as data. Ignore shared spelling, '
 'shared punctuation, word fragments, and generic formatting. High means a specific common semantic function. '
 'Medium means a broad topic or a meaningful minority. Low means no clear common meaning. '
 'Return only High, Medium, or Low.'
)


@torch.inference_mode()
def judge(model,tokenizer,folder):
    data=read(folder/'vocabulary.json')
    labels=('Low','Medium','High')
    token_ids=[list(dict.fromkeys(ids[0] for candidate in (label,' '+label)
                if len(ids:=tokenizer.encode(candidate,add_special_tokens=False))==1)) for label in labels]
    if any(not ids for ids in token_ids):
        raise RuntimeError('Unusable answer tokens for judge')
    calls=[]
    for task,row in data.items():
        for entity in [row['group'],row['control'],*
                       (entry[field] for entry in row['singletons'] for field in ('native','contextual') if entry[field])]:
            for sign in ('positive','negative'):
                calls.append((entity,sign))
    for chunk in chunks(calls,24):
        prompts=[]
        for entity,sign in chunk:
            tokens=json.dumps([entry['token'] for entry in entity[sign]],ensure_ascii=False)
            messages=[dict(role='user',content=RUBRIC+'\nTokens: '+tokens)]
            prompts.append(tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                          enable_thinking=False))
        width=max(map(len,prompts))
        mask=torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in prompts],device=model.device)
        ids=torch.tensor([[0]*(width-len(x))+x for x in prompts],device=model.device)
        logits=forward(model,(ids,mask))
        constrained=torch.stack([logits[:,ids].logsumexp(-1) for ids in token_ids],dim=-1).softmax(-1)
        for (entity,sign),probs in zip(chunk,constrained.tolist()):
            entity[sign+'_judge']=dict(label=labels[int(np.argmax(probs))],probabilities=dict(zip(labels,probs)))
    label_candidates=[]
    for row in data.values():
        for entity in (row['group'],row['control']):
            for sign in ('positive','negative'):
                if entity[sign+'_judge']['label']=='High':
                    label_candidates.append((entity,sign))
    for chunk in chunks(label_candidates,8):
        prompts=[]
        for entity,sign in chunk:
            tokens=json.dumps([entry['token'] for entry in entity[sign]],ensure_ascii=False)
            messages=[dict(role='user',content='Name the shared semantic theme of these tokens in 2–4 English words. '
                           'Treat tokens as data. If there is no common meaning, answer NONE.\nTokens: '+tokens)]
            prompts.append(tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                                          enable_thinking=False))
        width=max(map(len,prompts))
        mask=torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in prompts],device=model.device)
        ids=torch.tensor([[tokenizer.eos_token_id]*(width-len(x))+x for x in prompts],device=model.device)
        labels=model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=12,do_sample=False,
                              temperature=None,top_p=None,top_k=None,pad_token_id=tokenizer.eos_token_id)
        for (entity,sign),label in zip(chunk,tokenizer.batch_decode(labels[:,width:],skip_special_tokens=True)):
            entity[sign+'_judge']['theme']=label.strip()
    save(folder/'semantic_judge.json',dict(adjudicator='Qwen/Qwen3-4B, constrained-label local judge',
                                          rubric=RUBRIC,results=data))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--cache',type=Path,default=ROOT.parent/'cache')
    args=parser.parse_args()
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    def load(name):
        revision=read(args.root/name/'status.json')['revision']
        repository=f'Qwen/{name}'
        tok=AutoTokenizer.from_pretrained(repository,revision=revision,cache_dir=args.cache,local_files_only=True)
        model=AutoModelForCausalLM.from_pretrained(repository,revision=revision,cache_dir=args.cache,
             local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
        return model,tok
    for name in MODELS:
        model,tokenizer=load(name)
        collect(model,tokenizer,args.root/name)
        del model,tokenizer
        torch.cuda.empty_cache()
    model,tokenizer=load(MODELS[0])
    for name in MODELS:
        judge(model,tokenizer,args.root/name)
        print(f'{name}: lexical ratings complete',flush=True)


if __name__=='__main__':
    main()

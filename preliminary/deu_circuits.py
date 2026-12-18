#!/usr/bin/env python3
"""Screen Qwen3 DEUs, propose full-depth paths and test them on reasoning data."""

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
import re
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from methods.stripv3.stripv3_data import check_disjoint, get_rows, tokenize


TASKS = dict(arcc=200, arce=200, boolq=900, obqa=128, piqa=240, siqa=128, winogrande=240, hellaswag=360)
SITES = ('q_proj','k_proj','v_proj','o_proj','up_proj','down_proj')
PROJECTION_SCOPES = {'all': SITES, 'up-down': ('up_proj', 'down_proj')}
MODELS = ('Qwen3-4B','Qwen3-8B','Qwen3-14B')
ROOT = Path(__file__).resolve().parents[1]


def save(path, value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temp.replace(path)


def chunks(seq,n):
    for start in range(0,len(seq),n):
        yield seq[start:start+n]


def load_cases(tokenizer,data,count):
    rng=np.random.default_rng(25252)
    cases=[]
    for task,length in TASKS.items():
        settings=SimpleNamespace(dataset_name=task,train_file=str(data/task/'train.jsonl'),
                                 validation_file=str(data/task/'eval.jsonl'))
        pools={role:get_rows(settings,role) for role in ('fit','eval')}
        selected={}
        for role,rows in pools.items():
            # For choice-token margins keep only rows with a unique labeled answer.
            candidates=[]
            for row in rows:
                labels=['yes','no'] if task=='boolq' else re.findall(r'^([A-E]):',row['prompt'],re.M)
                answer=row['response'].strip()
                if len(set(labels))>=2 and answer in labels:
                    candidates.append((row,list(dict.fromkeys(labels))))
            if len(candidates)<count:
                raise ValueError(f'{task}/{role}: only {len(candidates)} eligible rows')
            picks=rng.choice(len(candidates),count,replace=False)
            selected[role]=[candidates[i][0] for i in picks]
            lengths=tokenize(selected[role],tokenizer,length,32)
            for i,encoded in zip(picks,lengths):
                row,labels=candidates[i]
                answer_ids=[tokenizer.encode(label,add_special_tokens=False) for label in labels]
                if any(len(ids)!=1 for ids in answer_ids) or len({ids[0] for ids in answer_ids})!=len(labels):
                    raise ValueError((task,labels,answer_ids))
                cases.append(dict(task=task,split=role,**row,option_labels=labels,
                    input_ids=encoded['input_ids'][:encoded['prompt_length']].tolist(),
                    option_ids=[ids[0] for ids in answer_ids],target=labels.index(row['response'].strip())))
        check_disjoint(selected)
    return cases


def module_map(model, sites=SITES):
    result={}
    for layer,block in enumerate(model.model.layers):
        for name in sites:
            owner=block.self_attn if name in SITES[:4] else block.mlp
            result[layer,name]=getattr(owner,name)
    return result


def batch_inputs(cases,device):
    width=max(len(case['input_ids']) for case in cases)
    n=max(len(case['option_ids']) for case in cases)
    ids=[]; mask=[]; options=[]; valid=[]
    for case in cases:
        padding=width-len(case['input_ids'])
        ids.append([0]*padding+case['input_ids'])
        mask.append([0]*padding+[1]*len(case['input_ids']))
        options.append(case['option_ids']+[0]*(n-len(case['option_ids'])))
        valid.append([True]*len(case['option_ids'])+[False]*(n-len(case['option_ids'])))
    ids,mask,options,valid=[torch.tensor(value,device=device) for value in (ids,mask,options,valid)]
    targets=torch.tensor([case['target'] for case in cases],device=device)
    return ids,mask,options,valid,targets


def forward(model,batch):
    ids,mask,*_=batch
    return model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),
                 logits_to_keep=1,use_cache=False).logits[:,0].float()


def margins(logits,batch):
    _,_,options,valid,target=batch
    choices=logits.gather(1,options).masked_fill(~valid,-torch.inf)
    true=choices.gather(1,target[:,None])[:,0]
    foil=choices.masked_fill(F.one_hot(target,choices.shape[1]).bool(),-torch.inf)
    return true-foil.logsumexp(-1),choices.argmax(-1)==target


def capture(model,modules,cases,batch_size):
    """One reverse-mode pass per batch. Q/K/V include context positions too."""
    collected={key:[] for key in modules}
    for group in chunks(cases,batch_size):
        batch=batch_inputs(group,model.device)
        mask=batch[1].float()
        selected=torch.stack((mask/mask.sum(-1,keepdim=True),F.one_hot(
            torch.full((len(group),),mask.shape[1]-1,device=mask.device),mask.shape[1]).float()),dim=1)
        with ExitStack() as stack:
            for key,module in modules.items():
                def hook(_module,inputs,result,key=key):
                    x=(selected @ inputs[0].detach().float()).cpu()
                    def capture_gradient(gradient):
                        g=(selected @ gradient.detach().float()).cpu()
                        collected[key].append((x,g))
                    result.register_hook(capture_gradient)
                stack.callback(module.register_forward_hook(hook).remove)
            embedding=model.get_input_embeddings()
            stack.callback(embedding.register_forward_hook(lambda _m,_i,o:o.detach().requires_grad_()).remove)
            logits=forward(model,batch)
            margins(logits,batch)[0].sum().backward()
    return {key:tuple(torch.cat(parts) for parts in zip(*rows)) for key,rows in collected.items()}


def spectrum(weight):
    # Full reduced spectrum from the smaller Gram matrix. Check reconstruction with probes.
    w=weight.detach().float()
    transposed=w.shape[0]>w.shape[1]
    a=w.T if transposed else w
    eigen,u=torch.linalg.eigh(a@a.T)
    u=u.flip(1).contiguous()
    singular=eigen.flip(0).clamp_min(0).sqrt()
    right=u.T@a  # diag(s) @ Vh. This also preserves projected weights near zero singular values.
    if transposed:
        v=right.T/singular.clamp_min(1e-10)
        left=v
        right=singular[:,None]*u.T
    else:
        left=u
    rng=torch.Generator(device=w.device).manual_seed(88)
    probe=torch.randn(w.shape[1],4,generator=rng,device=w.device)
    actual=w@probe
    error=float((left@(right@probe)-actual).norm()/actual.norm())
    if not np.isfinite(error) or error>2e-4:
        u,s,vh=torch.linalg.svd(w,full_matrices=False,driver='gesvd')
        left,right,singular=u,s[:,None]*vh,s
        error=float((left@(right@probe)-actual).norm()/actual.norm())
    if not np.isfinite(error) or error>2e-4:
        raise RuntimeError(f'SVD reconstruction error {error}')
    return left,right,singular,error


def screen(model,modules,cases,output,batch_size):
    calibration=[c for c in cases if c['split']=='fit']
    signals=capture(model,modules,calibration,batch_size)
    factors={}; profiles={task:defaultdict(list) for task in TASKS}; metadata=[]
    folder=output/'screen'
    folder.mkdir(exist_ok=True)
    for (layer,name),module in modules.items():
        u,right,s,error=spectrum(module.weight)
        x,g=signals.pop((layer,name))
        d=x.to(model.device)@right.T
        e=g.to(model.device)@u
        # Product of context averages plus a separate final-position term.
        scores=(d*e).mean(dim=1)
        stored=set()
        d_cpu=d.cpu().numpy(); score_cpu=scores.cpu().numpy()
        for task in TASKS:
            indices=np.asarray([case['task']==task for case in calibration])
            local=score_cpu[indices]
            strength=np.abs(local.mean(axis=0))
            choices=np.argsort(-strength,kind='stable')[:3]
            for i in choices:
                i=int(i); stored.add(i)
                profiles[task][layer].append(((layer,name,i), local[:,i], d_cpu[indices,1,i]))
        components=sorted(stored)
        for i in components:
            factors[layer,name,i]=(u[:,i].contiguous().clone(),right[i].clone())
        np.savez_compressed(npz_path(folder/f'{layer:02d}_{name}.npz'),singular_values=s.cpu().numpy(),
                            coefficients=d_cpu,margin_proxy=score_cpu,shortlist=components)
        metadata.append(dict(layer=layer,module=name,rank=len(s),reconstruction_error=error))
        if name==SITES[-1]:
            print(f'{output.name}: scanned {layer+1}/{len(model.model.layers)} layers',flush=True)
    save(output/'inventory.json',metadata)
    return profiles,factors


def chain(layers):
    """Maximum-weight path through a calibration-only layered graph."""
    scores=[]; back=[]
    for candidates in layers.values():
        values=np.array([abs(c[1].mean()) for c in candidates])
        scaled=values/(values.max()+1e-12)
        response=np.stack([c[1] for c in candidates])
        activity=np.stack([c[2] for c in candidates])
        z=activity-activity.mean(1,keepdims=True)
        z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
        if scores:
            adjacency=np.abs(previous@z.T)
            paths=scores[-1][:,None]+.35*adjacency
            back.append(paths.argmax(0))
            scaled=scaled+paths.max(0)
        previous=z
        scores.append(scaled)
    indices=[int(scores[-1].argmax())]
    for row in reversed(back):
        indices.append(int(row[indices[-1]]))
    return [row[index][0] for row,index in zip(layers.values(),reversed(indices))]


@torch.inference_mode()
def predict(model,modules,factors,cases,masks,batch_size=4,probe=None):
    """Ablate selected DEUs at all positions; select retained subspaces for keep-only."""
    observations=[]; all_logits=[]
    for group in chunks(cases,batch_size):
        batch=batch_inputs(group,model.device)
        order=defaultdict(list)
        mode,nodes=masks
        for node in nodes:
            order[node[:2]].append(node)
        with ExitStack() as stack:
            keys=list(modules) if mode=='keep' else list(order)
            for key in keys:
                module=modules[key]
                vectors=order[key]
                left=torch.stack([factors[node][0] for node in vectors],dim=1) if vectors else None
                right=torch.stack([factors[node][1] for node in vectors]) if vectors else None
                def intervene(mod,inp,out,left=left,right=right):
                    if left is None:
                        return torch.zeros_like(out) if mod.bias is None else mod.bias.expand_as(out)
                    selected=(inp[0].float()@right.T)@left.T
                    if mode=='keep':
                        return (selected if mod.bias is None else selected+mod.bias).to(out.dtype)
                    return (out.float()-selected).to(out.dtype)
                stack.callback(module.register_forward_hook(intervene).remove)
            if probe is not None:
                right=factors[probe][1]
                def record(_module,inputs):
                    coefficient=inputs[0].float()@right
                    observations.extend(coefficient[:,-1].tolist())
                stack.callback(modules[probe[:2]].register_forward_pre_hook(record).remove)
            all_logits.append(forward(model,batch).cpu())
    return torch.cat(all_logits),np.array(observations)


def stats(clean,changed,cases):
    batch=batch_inputs(cases,torch.device('cpu'))
    base,correct=margins(clean,batch)
    new,pred=margins(changed,batch)
    p=clean.log_softmax(-1); q=changed.log_softmax(-1)
    kl=(p.exp()*(p-q)).sum(-1).clamp_min(0)
    return dict(kl=kl.tolist(),margin_drop=(base-new).tolist(),correct=pred.tolist(),baseline_correct=correct.tolist())


def score_rows(model,modules,factors,cases,clean,mode,nodes,batch):
    logits,_=predict(model,modules,factors,cases,(mode,nodes),batch)
    return stats(clean,logits,cases),logits


def run(args):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    output=args.out/args.model
    output.mkdir(parents=True,exist_ok=True)
    previous=ROOT/'reference/NaNA_reproduce/results/deu_pruning/adjacent_v2'/args.model/'metadata.json'
    revision=json.loads(previous.read_text())['revision']
    model_id=f'Qwen/{args.model}'
    tokenizer=AutoTokenizer.from_pretrained(model_id,revision=revision,cache_dir=args.cache,local_files_only=True)
    cases=load_cases(tokenizer,args.data,args.samples)
    save(output/'cases.json',cases)
    model=AutoModelForCausalLM.from_pretrained(model_id,revision=revision,cache_dir=args.cache,local_files_only=True,
                                     dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    model.requires_grad_(False)
    modules=module_map(model, PROJECTION_SCOPES[args.projection_scope])
    profiles,factors=screen(model,modules,cases,output,args.batch)
    paths={task:chain(levels) for task,levels in profiles.items()}
    save(output/'paths.json',paths)
    holdout=[c for c in cases if c['split']=='eval']
    baseline,_=predict(model,modules,factors,holdout,('drop',[]),args.batch)
    union=set(node for path in paths.values() for node in path)
    results={}
    rng=np.random.default_rng(11)
    for task,path in paths.items():
        own=[i for i,c in enumerate(holdout) if c['task']==task]
        group,_=score_rows(model,modules,factors,holdout,baseline,'drop',path,args.batch)
        paired=[]
        for _ in range(3):
            controls=[]
            for node in path:
                alternatives=[key for key in factors if key[:2]==node[:2] and key not in union]
                if not alternatives:
                    alternatives=[key for key in factors if key[:2]==node[:2] and key!=node]
                controls.append(alternatives[int(rng.integers(len(alternatives)))])
            control,_=score_rows(model,modules,factors,holdout,baseline,'drop',controls,args.batch)
            paired.append(dict(nodes=controls,unassigned_only=all(node not in union for node in controls),metrics=control))
        own_cases=[holdout[i] for i in own]; own_clean=baseline[own]
        singles=[]
        for node in path:
            score,_=score_rows(model,modules,factors,own_cases,own_clean,'drop',[node],args.batch)
            singles.append(dict(node=node,metrics=score))
        # Probe every proposed adjacent edge on new contexts and compare with a matched source.
        edges=[]
        probes=own_cases[:min(len(own_cases),4)]
        for source,target in zip(path,path[1:]):
            alternatives=[k for k in factors if k[:2]==source[:2] and k!=source]
            control=alternatives[int(rng.integers(len(alternatives)))]
            _,clean=predict(model,modules,factors,probes,('drop',[]),args.batch,probe=target)
            _,ablated=predict(model,modules,factors,probes,('drop',[source]),args.batch,probe=target)
            _,random=predict(model,modules,factors,probes,('drop',[control]),args.batch,probe=target)
            edges.append(dict(source=source,target=target,control=control,baseline=clean.tolist(),
                              ablated=ablated.tolist(),control_ablated=random.tolist()))
        # Causal vocabulary readout uses full-model logit changes for all projection types.
        group_logits,_=predict(model,modules,factors,own_cases,('drop',path),args.batch)
        effect=(own_clean-group_logits).mean(0)
        positive=torch.topk(effect,20).indices.tolist(); negative=torch.topk(-effect,20).indices.tolist()
        results[task]=dict(path=path,task_indices=own,group_metrics=group,matched_groups=paired,
            singleton_metrics=singles,edges=edges,edge_case_ids=[c['id'] for c in probes],
            causal_vocabulary={name:[dict(id=i,token=tokenizer.decode([i]),delta=float(effect[i])) for i in ids]
                              for name,ids in [('positive',positive),('negative',negative)]})
        save(output/'causal.json',results)
        print(f'{args.model}: {task} path, singletons and held-out edges complete',flush=True)
    retained,_=score_rows(model,modules,factors,holdout,baseline,'keep',sorted(union),args.batch)
    save(output/'unassigned.json',dict(group_members=len(union),
     total_deus=sum(min(m.weight.shape) for m in modules.values()),remove_all_unassigned=retained))
    save(output/'status.json',dict(state='complete',model=model_id,revision=revision,samples_per_split=args.samples,
                                 gpu=torch.cuda.get_device_name(), projection_scope=args.projection_scope))


if __name__=='__main__':
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--model',choices=MODELS,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--projection-scope',choices=PROJECTION_SCOPES,default='all')
    parser.add_argument('--data',type=Path,default=ROOT/'data/stripv3')
    parser.add_argument('--cache',type=Path,default=ROOT.parent/'cache')
    parser.add_argument('--samples',type=int,default=12)
    parser.add_argument('--batch',type=int,default=4)
    run(parser.parse_args())

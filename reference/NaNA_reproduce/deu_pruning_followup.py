#!/usr/bin/env python3
"""Cross-domain tests of the eight hypotheses from the adjacent-layer pilot."""

import sys as _npz_sys
from pathlib import Path as _NpzPath
_npz_repo = next(parent for parent in _NpzPath(__file__).resolve().parents
                 if (parent / "npz_storage.py").is_file())
_npz_sys.path.insert(0, str(_npz_repo))
from npz_storage import npz_path, npz_glob

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from deu_pruning import Sweep, evaluate_padded, save_json, save_npz
from plot_deu_concentration import hhi


# Four independent tasks. Completions supply the first next-token target and foil.
ITEMS = {
    'agreement': [
        ('The analyst beside the reporters', ' is', ' are'), ('The analysts beside the reporter', ' are', ' is'),
        ('The package under the desks', ' was', ' were'), ('The packages under the desk', ' were', ' was'),
        ('The farmer near the tractors', ' has', ' have'), ('The farmers near the tractor', ' have', ' has'),
        ('The director behind the actors', ' does', ' do'), ('The directors behind the actor', ' do', ' does'),
    ],
    'factual': [
        ('The capital of Portugal is', ' Lisbon', ' Madrid'), ('The largest planet is', ' Jupiter', ' Mars'),
        ('The capital of Canada is', ' Ottawa', ' Toronto'), ('The opposite of north is', ' south', ' east'),
        ('The freezing point of water in Celsius is', ' 0', ' 10'), ('The chemical symbol for oxygen is', ' O', ' H'),
        ('The capital of Japan is', ' Tokyo', ' Seoul'), ('The currency of Japan is the', ' yen', ' euro'),
    ],
    'arithmetic': [
        (f'The answer to {x} + {y} is', f' {x+y}', f' {x+y+1}')
        for x, y in [(2, 4), (1, 6), (3, 5), (2, 3), (4, 5), (1, 3), (2, 5), (3, 3)]
    ],
    'prose': [
        ('After walking in the rain, her clothes were', ' wet', ' dry'),
        ('To see in the dark, he turned on the', ' light', ' oven'),
        ('He opened the book and turned the first', ' page', ' wheel'),
        ('She peeled the banana before taking a', ' bite', ' seat'),
        ('She put the letter into an', ' envelope', ' oven'),
        ('She poured the hot tea into a', ' cup', ' shoe'),
        ('The driver put the key in the', ' ignition', ' fridge'),
        ('He wore gloves because his hands were', ' cold', ' clean'),
    ],
}


def build_cases(tokenizer):
    cases = []
    prefix = 'Read the following carefully. Give a natural and accurate completion. Think about the wording and context. '
    for task, items in ITEMS.items():
        for example, (prompt, target, foil) in enumerate(items):
            for long in (False, True):
                text = prefix + prompt if long else prompt
                tokens = tokenizer.encode(text, add_special_tokens=False)
                continuations = [tokenizer.encode(text + ending, add_special_tokens=False)
                                 for ending in (target, foil)]
                for joint in continuations:
                    if joint[:len(tokens)] != tokens or len(joint) <= len(tokens):
                        raise ValueError((text, target, foil))
                offset = len(tokens)
                while (offset < min(map(len,continuations)) and
                       continuations[0][offset] == continuations[1][offset]):
                    offset += 1
                if offset == min(map(len,continuations)):
                    raise ValueError((text, target, foil))
                tokens = continuations[0][:offset]
                target_ids = [sequence[offset] for sequence in continuations]
                cases.append(dict(task=task, example=example, long=long, prompt=text, input_ids=tokens,
                                  target=target, foil=foil, target_id=target_ids[0], foil_id=target_ids[1]))
    return cases


def batch_metrics(sweep, masks, rows, all_positions=True, batch_size=4):
    clean, _ = evaluate_padded(sweep, [()], batch_size, rows=rows, all_positions=all_positions)
    values = []
    for start in range(0, len(masks), batch_size):
        logits, _ = evaluate_padded(sweep, masks[start:start+batch_size], batch_size, rows=rows,
                                    all_positions=all_positions)
        values.append(sweep.metrics(logits, clean, rows))
    return np.concatenate(values)


def search_experiment(sweep, pilot, output):
    pool = [tuple(x) for x in json.loads((pilot/'search.json').read_text())['pool']]
    with (pilot/'interactions.csv').open() as source:
        candidates = list(csv.DictReader(source))
    rng = np.random.default_rng(210)
    count = len(sweep.model.model.layers)
    rank = sweep.model.config.hidden_size
    # Add independently sampled candidates across depth and rank, shared by all strategies.
    extras = []
    for region in np.array_split(np.arange(count), 3):
        while sum(layer in region for layer, _ in extras) < 4:
            candidate = (int(rng.choice(region)), int(rng.integers(rank)))
            if candidate not in pool and candidate not in extras:
                extras.append(candidate)
    pool.extend(extras)
    masks = [(), *((unit,) for unit in pool)]
    masks.extend(tuple(pool[i] for i in choice) for choice in itertools.combinations(range(12), 2))
    rows = list(range(len(sweep.cases)))
    metrics = batch_metrics(sweep, masks, rows)
    save_npz(output/'single_pairs.npz', metrics=metrics)
    save_json(output/'single_pairs.json', {'masks': masks, 'metric_order': ['target_logit','foil_logit','nll','kl']})
    singles = metrics[1:len(pool)+1,:,3]
    fold_indices = [[i for i, case in enumerate(sweep.cases) if case['task']==task] for task in ITEMS]
    # All strategy selection and protection are recalculated with each held-out domain excluded.
    evaluated = []
    for fold, (task, test) in enumerate(zip(ITEMS, fold_indices)):
        train = [i for i in rows if i not in test]
        train_domains = np.stack([singles[:,idx].mean(-1) for j,idx in enumerate(fold_indices) if j!=fold])
        static = train_domains.mean(0)
        risk = train_domains.max(0)
        veto = set(np.argsort(risk)[-4:].tolist())
        alternatives = {}
        for budget in (4,8):
            ordered = np.argsort(static).tolist()
            alternatives[(budget,'one_shot')] = tuple(sorted(ordered[:budget]))
            alternatives[(budget,'protected_static')] = tuple(sorted([i for i in ordered if i not in veto][:budget]))
            alternatives[(budget,'random')] = tuple(sorted(np.random.default_rng(650+fold+budget).choice(
                len(pool),size=budget,replace=False).tolist()))
        cache = {}
        def evaluate(keys):
            missing = [key for key in dict.fromkeys(keys) if key not in cache]
            if missing:
                observed = batch_metrics(sweep, [tuple(pool[i] for i in key) for key in missing], train)
                for key, metric in zip(missing, observed):
                    cache[key] = float(metric[:,3].mean())
            return [cache[key] for key in keys]
        for protected in (False,True):
            chosen = ()
            for step in range(8):
                allowed = [i for i in ordered if i not in chosen and (not protected or i not in veto)]
                if protected and len(allowed)>4:
                    allowed = allowed[:4]
                proposed = [tuple(sorted((*chosen,i))) for i in allowed]
                chosen = proposed[int(np.argmin(evaluate(proposed)))]
                if step+1 in (4,8):
                    alternatives[(step+1,'protected_local' if protected else 'recomputed_greedy')] = chosen
        for (budget,method),ids in alternatives.items():
            evaluated.append(dict(task=task,budget=budget,method=method,ids=ids,
                                  mask=[pool[i] for i in ids], test_indices=test,
                                  train_kl=evaluate([ids])[0]))
        for entry, value in zip(evaluated[-len(alternatives):],batch_metrics(
                sweep,[tuple(pool[i] for i in ids) for ids in alternatives.values()],test)):
            entry.update(test_metrics=value.tolist(),test_kl=float(value[:,3].mean()))
        print(f'{output.name}: held-out {task} strategies complete',flush=True)
    save_json(output/'strategy.json', {'pool':pool,'folds':evaluated})
    return candidates, pool


def propagation(sweep, candidates, output):
    count = len(sweep.model.model.layers)
    examples = []
    for layer in (0,count//2,count-9):
        choices = [row for row in candidates if int(row['layer'])==layer]
        sources = sorted(set(int(row['source']) for row in choices))
        observe = [layer+gap for gap in (1,2,4,8)]
        masks = [(), *((((layer,source),)) for source in sources)]
        rows = list(range(0,len(sweep.cases),2))
        logits, measured = sweep.forward(masks=masks,observe=observe,rows=rows,all_positions=True)
        detector_before = []
        detector_after = []
        score_before = []
        score_after = []
        head = sweep.model.get_output_embeddings().weight[sweep.targets[rows]].float()
        for target in observe:
            values = measured[target]
            effectors = head @ sweep.factors_for(target)[0]
            detector_before.append(values[0].cpu().numpy())
            detector_after.append(values[1:].cpu().numpy())
            score_before.append((values[0]*effectors).cpu().numpy())
            score_after.append((values[1:]*effectors).cpu().numpy())
        before,after = np.stack(detector_before),np.stack(detector_after)
        joint_before,joint_after = np.stack(score_before),np.stack(score_after)
        save_npz(output/f'propagation_{layer:02d}.npz',source_ids=sources,destination_layers=observe,
                 case_rows=rows, detector_before=before,detector_after=after,
                 joint_before=joint_before,joint_after=joint_after,
                 relative_output_delta=np.linalg.norm(after-before[:,None],axis=-1)/
                     np.maximum(np.linalg.norm(before,axis=-1)[:,None],1e-12),
                 detector_hhi_delta=hhi(after,-1)-hhi(before,-1)[:,None],
                 joint_hhi_delta=hhi(joint_after,-1)-hhi(joint_before,-1)[:,None],
                 output_metrics=sweep.metrics(logits,logits[:1],rows))
        examples.append(layer)
    print(f'{output.name}: propagation and concentration complete',flush=True)


def causal_and_positions(sweep,candidates,output):
    # Pilot candidate selection is independent of the fresh prompts used here.
    selected = sorted(candidates,key=lambda r:abs(float(r['test_interaction_all_positions'])),reverse=True)[:10]
    rows = list(range(len(sweep.cases)))
    comparisons, rescues = [],[]
    for item in selected:
        layer,source,target = int(item['layer']),int(item['source']),int(item['target'])
        first,second = (layer,source),(layer+1,target)
        masks = [(),(first,),(second,),(first,second)]
        comparisons.append(np.stack([batch_metrics(sweep,masks,rows,scope) for scope in (False,True)]))
        clean,observed = sweep.forward(observe=(layer+1,),rows=rows,all_positions=True)
        clean_coeff = observed[layer+1][0,:,target]
        u,s,vh = sweep.factors_for(layer+1)
        def patch(_module, inputs, result):
            activation = inputs[0][:,-1].float()
            now = (activation @ vh[target]) * s[target]
            changed = result.clone()
            changed[:,-1] = (result[:,-1].float() +
                             (clean_coeff-now)[:,None]*u[:,target]).to(result.dtype)
            return changed
        ablated,_ = sweep.forward(removed=(first,),rows=rows,all_positions=True)
        handle=sweep.projection(layer+1).register_forward_hook(patch)
        try:
            restored,_=sweep.forward(removed=(first,),rows=rows,all_positions=True)
        finally:
            handle.remove()
        rescues.append(sweep.metrics(torch.cat((clean,ablated,restored)),clean,rows))
    save_npz(output/'causal_positions.npz',metrics=np.stack(comparisons),patch_back=np.stack(rescues))
    save_json(output/'causal_positions.json',{'candidates':selected,'scope':['last','all'],
              'mask_order':['clean','source','target','both'],'patch_order':['clean','source','patch_target_last']})
    print(f'{output.name}: patch-back and position/length comparisons complete',flush=True)


def rotation(sweep,output):
    count = len(sweep.model.model.layers)
    rows = list(range(0,len(sweep.cases),4))
    payload = []
    for layer in (0,count//2,count-1):
        u,s,vh=sweep.factors_for(layer)
        gaps=((s[:-1]-s[1:])/s[:-1].clamp_min(1e-10)).cpu().numpy()
        k=int(np.argmin(gaps))
        units=((layer,k),(layer,k+1))
        masks=[(),(units[0],),(units[1],),units]
        reference=batch_metrics(sweep,masks,rows)
        angle=float(np.pi/4)
        q=torch.tensor([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]],
                       device=u.device,dtype=u.dtype)
        idx=slice(k,k+2)
        clean_factors=(u,s,vh)
        uu,ss,vv=u.clone(),s.clone(),vh.clone()
        uu[:,idx]=u[:,idx]@q
        vv[idx]=q.T@(s[idx,None]*vh[idx])
        ss[idx]=1
        sweep.factors[layer]=(uu,ss,vv)
        try:
            rotated=batch_metrics(sweep,masks,rows)
        finally:
            sweep.factors[layer]=clean_factors
        payload.append(dict(layer=layer,components=[k,k+1],relative_gap=float(gaps[k]),
                            reference=reference.tolist(),rotated=rotated.tolist(),case_rows=rows))
    save_json(output/'rotation.json',payload)


def precision(sweep,pool,output):
    rows=list(range(0,len(sweep.cases),8))
    masks=[(),(pool[0],),(pool[1],),tuple(pool[:4])]
    def slot_trials():
        trials=[]
        for order in ((0,1,2,3),(2,0,3,1),(0,1,2,3)):
            logits,_=sweep.forward(masks=[masks[i] for i in order],rows=rows,all_positions=True)
            logits=logits[list(np.argsort(order))]
            trials.append(sweep.metrics(logits,logits[:1],rows))
        return np.stack(trials)
    bf16=slot_trials()
    # Re-evaluate the same rounded checkpoint weights and frozen SVD basis in FP32.
    sweep.model.float()
    fp32=slot_trials()
    save_npz(output/'precision.npz',bf16=bf16,fp32=fp32,case_rows=rows)
    save_json(output/'precision.json',{'masks':masks,'slots':[[0,1,2,3],[2,0,3,1],[0,1,2,3]]})


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--model',required=True)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--pilot',type=Path,required=True)
    parser.add_argument('--cache',type=Path,required=True)
    args=parser.parse_args()
    output=args.root/args.model
    output.mkdir(parents=True,exist_ok=True)
    pilot=args.pilot/args.model
    revision=json.loads((pilot/'metadata.json').read_text())['revision']
    model_id=f'Qwen/{args.model}'
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(8)
    tokenizer=AutoTokenizer.from_pretrained(model_id,revision=revision,cache_dir=args.cache,local_files_only=True)
    cases=build_cases(tokenizer)
    save_json(output/'cases.json',cases)
    model=AutoModelForCausalLM.from_pretrained(model_id,revision=revision,cache_dir=args.cache,local_files_only=True,
              dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    sweep=Sweep(model,cases)
    candidates,pool=search_experiment(sweep,pilot,output)
    propagation(sweep,candidates,output)
    causal_and_positions(sweep,candidates,output)
    rotation(sweep,output)
    precision(sweep,pool,output)
    save_json(output/'status.json',{'state':'complete','revision':revision,'cases':len(cases)})
    print(f'{args.model}: complete',flush=True)


if __name__=='__main__':
    main()

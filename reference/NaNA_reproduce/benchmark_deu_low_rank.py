#!/usr/bin/env python3
"""Measure deployed down-projection rank pruning with two real dense matmuls."""

import sys as _npz_sys
from pathlib import Path as _NpzPath
_npz_repo = next(parent for parent in _NpzPath(__file__).resolve().parents
                 if (parent / "npz_storage.py").is_file())
_npz_sys.path.insert(0, str(_npz_repo))
from npz_storage import npz_path, npz_glob

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from deu_pruning import Sweep, save_json, save_npz


class FactoredProjection(nn.Module):
    def __init__(self,left,right,bias):
        super().__init__()
        self.register_buffer('left',left.contiguous())
        self.register_buffer('right',right.contiguous())
        self.register_buffer('bias',bias)

    def forward(self,inputs):
        return F.linear(F.linear(inputs,self.right),self.left,self.bias)


def mib(size):
    return size/(1024**2)


def timing(sweep,rows):
    args=dict(input_ids=sweep.inputs[rows],attention_mask=sweep.mask[rows],
              position_ids=sweep.positions[rows],logits_to_keep=1,use_cache=True)
    prefill,decode=[],[]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for i in range(10):
        start=torch.cuda.Event(enable_timing=True)
        middle=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        start.record()
        initial=sweep.model(**args)
        middle.record()
        result=sweep.model(input_ids=initial.logits[:,-1].argmax(-1,keepdim=True),
            attention_mask=F.pad(args['attention_mask'],(0,1),value=1),
            position_ids=args['position_ids'][:,-1:]+1,past_key_values=initial.past_key_values,
            logits_to_keep=1,use_cache=True)
        end.record()
        end.synchronize()
        if i>=3:
            prefill.append(start.elapsed_time(middle))
            decode.append(middle.elapsed_time(end))
        del initial,result
    return dict(prefill_ms=float(np.median(prefill)),decode_ms=float(np.median(decode)),
                prefill_samples_ms=prefill,decode_samples_ms=decode,
                peak_mib=mib(torch.cuda.max_memory_allocated()))


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--model',required=True)
    parser.add_argument('--cache',type=Path,required=True)
    args=parser.parse_args()
    folder=args.root/args.model
    meta=json.loads((folder/'status.json').read_text())
    cases=json.loads((folder/'cases.json').read_text())
    # Choose every other example for held-out evaluation, with short and long versions together.
    cal=[i for i,case in enumerate(cases) if case['example']%2==0]
    test=[i for i,case in enumerate(cases) if case['example']%2!=0]
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    model=AutoModelForCausalLM.from_pretrained(f'Qwen/{args.model}',revision=meta['revision'],cache_dir=args.cache,
                      local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    sweep=Sweep(model,cases)
    count=len(model.model.layers)
    layers=(count//4,count//2,count-2)
    originals={i:sweep.projection(i) for i in layers}
    clean_te,_=sweep.forward(rows=test)
    _,observed=sweep.forward(observe=layers,rows=cal)
    factors={}
    energy={}
    for i in layers:
        factors[i]=tuple(x.cpu() for x in sweep.factors_for(i))
        energy[i]=observed[i][0].square().mean(0).cpu()
    observed.clear()
    sweep.factors.clear()
    torch.cuda.empty_cache()
    dense_bytes=sum(x.weight.numel()*x.weight.element_size() for x in originals.values())
    timing_rows=test[-8:]
    baseline=timing(sweep,timing_rows)
    results=[dict(method='dense',rank_ratio=1.,kl=0.,weight_mib=mib(dense_bytes),**baseline)]
    all_metrics=[sweep.metrics(clean_te,clean_te,test)[0]]
    for module in originals.values():
        module.cpu()
    for ratio in (.25,.50):
        for method in ('random','singular','detector_energy'):
            selections={}
            total=0
            for i in layers:
                u,s,vh=factors[i]
                k=round(len(s)*ratio)
                if method=='random':
                    ids=torch.from_numpy(np.random.default_rng(i+312).choice(len(s),k,replace=False))
                elif method=='singular':
                    ids=torch.arange(k)
                else:
                    ids=torch.argsort(energy[i],descending=True)[:k]
                # Split the singular value across factors before converting to BF16.
                scale=s[ids].sqrt()
                left=(u[:,ids]*scale).to(device=sweep.device,dtype=torch.bfloat16)
                right=(vh[ids]*scale[:,None]).to(device=sweep.device,dtype=torch.bfloat16)
                bias=originals[i].bias
                replacement=FactoredProjection(left,right,bias.to(sweep.device) if bias is not None else None)
                model.model.layers[i].mlp.down_proj=replacement
                total+=(left.numel()+right.numel())*left.element_size()
                selections[str(i)]=ids.tolist()
            logits,_=sweep.forward(rows=test)
            metrics=sweep.metrics(logits,clean_te,test)[0]
            all_metrics.append(metrics)
            torch.cuda.empty_cache()
            duration=timing(sweep,timing_rows)
            results.append(dict(method=method,rank_ratio=ratio,kl=float(metrics[:,3].mean()),
                                nll=float(metrics[:,2].mean()),weight_mib=mib(total),components=selections,**duration))
    save_json(folder/'physical.json',{'layers':layers,'test_indices':test,'timed_indices':timing_rows,'rows':results})
    save_npz(folder/'physical_metrics.npz',metrics=np.stack(all_metrics))
    print(f'{args.model}: physical low-rank benchmark complete',flush=True)


if __name__=='__main__':
    main()

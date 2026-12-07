#!/usr/bin/env python3
"""Isolate the impact of a cross-task high-risk veto under paired random masks."""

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
from transformers import AutoModelForCausalLM

from deu_pruning import Sweep, save_json, save_npz
from deu_pruning_followup import batch_metrics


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
    pool=[tuple(x) for x in json.loads((folder/'strategy.json').read_text())['pool']]
    with np.load(npz_path(folder/'single_pairs.npz')) as data:
        singles=data['metrics'][1:1+len(pool),:,3]
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False
    model=AutoModelForCausalLM.from_pretrained(f'Qwen/{args.model}',revision=meta['revision'],cache_dir=args.cache,
                     local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa').eval()
    sweep=Sweep(model,cases)
    groups={task:[i for i,row in enumerate(cases) if row['task']==task]
            for task in dict.fromkeys(row['task'] for row in cases)}
    trials,raw=[],[]
    for fold,(task,rows) in enumerate(groups.items()):
        risk=np.stack([singles[:,other_rows].mean(-1)
                       for other,other_rows in groups.items() if other!=task]).max(0)
        veto=set(np.argsort(risk)[-4:].tolist())
        rng=np.random.default_rng(780+fold)
        orders=[rng.permutation(len(pool)).tolist() for _ in range(12)]
        for budget in (4,8):
            paired=[(order[:budget],[i for i in order if i not in veto][:budget]) for order in orders]
            masks=list(dict.fromkeys(tuple(sorted(indices)) for pair in paired for indices in pair))
            metrics=batch_metrics(sweep,[tuple(pool[i] for i in mask) for mask in masks],rows)
            index={mask:j for j,mask in enumerate(masks)}
            paired_metrics=np.stack([[metrics[index[tuple(sorted(ids))]] for ids in pair] for pair in paired])
            raw.append(paired_metrics)
            trials.append(dict(task=task,budget=budget,test_indices=rows,veto=sorted(veto),masks=paired))
    raw=np.stack(raw)
    save_npz(folder/'risk_protection.npz',metrics=raw)
    save_json(folder/'risk_protection.json',{'pool':pool,'trials':trials,'arms':['random','protected_random']})
    print(f'{args.model}: paired veto check complete',flush=True)


if __name__=='__main__':
    main()

"""Qwen3 V15 MLP-only BF16/INT2 reasoning experiment entry point."""
import argparse
import hashlib
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM, set_seed

from methods.stripv14.evaluation import Loader, TASKS, CACHE, evaluate
from methods.stripv15.data import prepare
from methods.stripv15.runtime import Settings, compress
from scripts.report_stripv15 import update as update_report


ROOT=Path(__file__).resolve().parent


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name('.'+path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temporary.replace(path)


def tag(value):return 'save_'+format(value,'.6g').replace('.','p')


def parse_args(argv=None):
    p=argparse.ArgumentParser(description='STRIPv15 MLP-only BF16/INT2 reasoning')
    p.add_argument('--model',default='Qwen/Qwen3-4B')
    p.add_argument('--savings',nargs='+',type=float,default=[.2,.3,.4,.5])
    p.add_argument('--tasks',nargs='+',choices=list(TASKS),default=list(TASKS))
    p.add_argument('--run')
    p.add_argument('--device',default='cuda')
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--calibration-tokens',type=int,default=512000)
    p.add_argument('--calibration-max-length',type=int,default=512)
    p.add_argument('--probe-examples',type=int,default=64)
    p.add_argument('--max-positions',type=int,default=128)
    p.add_argument('--tolerance',type=float,default=.005)
    p.add_argument('--mlp-max-output-error',type=float,default=.05)
    p.add_argument('--cache-dir',default=str(CACHE))
    p.add_argument('--smoke-test',action='store_true',help='Small random model; no official results')
    args=p.parse_args(argv)
    if not args.smoke_test and args.model!='Qwen/Qwen3-4B':
        p.error('This V15 runner currently supports Qwen/Qwen3-4B only')
    if len(set(args.savings))!=len(args.savings) or any(not 0<=v<1 for v in args.savings):
        p.error('Savings must be distinct fractions in [0,1)')
    if not args.tasks or len(set(args.tasks))!=len(args.tasks):p.error('Tasks must be unique')
    if min(args.batch,args.calibration_tokens,args.calibration_max_length,args.probe_examples,args.max_positions)<1:
        p.error('Batch, calibration, and probes must be positive')
    args.run=args.run or 'v15_'+datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S')
    if Path(args.run).name!=args.run or args.run in ('.','..'):p.error('Run must be one directory name')
    return args


@torch.no_grad()
def main(argv=None):
    os.chdir(ROOT)
    args=parse_args(argv);set_seed(args.seed);torch.set_num_threads(4)
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable')
    model_name='synthetic-qwen3' if args.smoke_test else 'Qwen3-4B'
    summary=Path('logs/summaries/stripv15')/model_name/args.run
    if summary.exists():raise FileExistsError(f'Use a fresh V15 run: {summary}')
    summary.mkdir(parents=True)
    write(summary/'run_config.json',vars(args))
    sources=[Path('run_stripv15.py'),*sorted(Path('methods/stripv15').glob('*.py')),
             Path('core/lowbit.py'),Path('accel/lowbit.py'),
             Path('methods/stripv14/calibration.py'),Path('methods/stripv14/hybrid_policy.py'),
             Path('methods/stripv14/evaluation.py'),Path('methods/stripv13/stripv13_eval.py')]
    write(summary/'source_fingerprint.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    if not args.smoke_test:update_report(args.run,model_name)
    if args.smoke_test:
        config=Qwen3Config(vocab_size=128,hidden_size=64,intermediate_size=256,
                           num_hidden_layers=2,num_attention_heads=4,
                           num_key_value_heads=2,head_dim=16,tie_word_embeddings=True)
        config._attn_implementation='sdpa'
        guide=[dict(input_ids=torch.randint(1,128,(1,12)),
                    attention_mask=torch.ones((1,12),dtype=torch.long)) for _ in range(3)]
        tokenizer=None
        def load():return Qwen3ForCausalLM(config).bfloat16().to(device).eval().requires_grad_(False)
    else:
        tokenizer=AutoTokenizer.from_pretrained(args.model,cache_dir=args.cache_dir,local_files_only=True)
        tokenizer.padding_side='left'
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        guide,manifest=prepare(tokenizer,args.tasks,total_tokens=args.calibration_tokens,
                               seed=args.seed,max_length=args.calibration_max_length)
        write(summary/'data_manifest.json',manifest)
        def load():
            return AutoModelForCausalLM.from_pretrained(args.model,cache_dir=args.cache_dir,
                local_files_only=True,torch_dtype=torch.bfloat16,
                attn_implementation='sdpa').to(device).eval().requires_grad_(False)
    for ratio in args.savings:
        out=Path('outputs/stripv15')/model_name/tag(ratio)/args.run
        logdir=Path('logs/stripv15')/model_name/tag(ratio)/args.run
        out.mkdir(parents=True,exist_ok=False);logdir.mkdir(parents=True,exist_ok=True)
        logger=logging.getLogger('stripv15');logger.handlers.clear();logger.setLevel(logging.INFO)
        handler=logging.FileHandler(logdir/'experiment.log');logger.addHandler(handler)
        def progress(event):
            message=json.dumps(event,ensure_ascii=False,allow_nan=False)
            print(message,flush=True);logger.info(message)
        model=load();model.config.use_cache=False
        settings=Settings(savings=ratio,tolerance=args.tolerance,
                          max_positions=args.max_positions,probe_examples=args.probe_examples,
                          mlp_max_output_error=args.mlp_max_output_error)
        progress(dict(event='start',target_savings=ratio,run=args.run,model=model_name))
        if getattr(guide,'gisp_all_options',False):guide.progress=progress
        result=compress(model,guide,settings,tokenizer=tokenizer,progress=progress)
        arrays={f'layer_{row["layer"]}_int2_channels':np.asarray(row['indices'],dtype=np.int32)
                for row in result.pop('memberships')}
        artifact=Path('npz_artifacts/stripv15')/model_name/tag(ratio)/args.run
        artifact.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(artifact/'memberships.npz',**arrays)
        result['membership_artifact']=str(artifact/'memberships.npz')
        write(out/'budget.json',result)
        metrics=dict(version='stripv15',algorithm=result['algorithm'],model=args.model,
                     run=args.run,budget=result,quality_accepted=result['quality_accepted'],
                     evaluation_complete=False,synthetic_smoke=args.smoke_test,datasets={})
        write(out/'metrics.json',metrics)
        if not args.smoke_test:update_report(args.run,model_name)
        if not args.smoke_test:
            for task in args.tasks:
                progress(dict(event='evaluate_task',target_savings=ratio,task=task))
                loader=Loader(task,tokenizer,batch=args.batch)
                loader.collect_resources=False
                score,_=evaluate(model,loader,device)
                metrics['datasets'][task]=score
                taskdir=out/task;taskdir.mkdir(exist_ok=True)
                write(taskdir/'metrics.json',score)
                with (taskdir/'predictions.jsonl').open('w') as f:
                    for row in loader.last_predictions:f.write(json.dumps(row,ensure_ascii=False)+'\n')
                write(out/'metrics.json',metrics)
                update_report(args.run,model_name)
        metrics['evaluation_complete']=True
        write(out/'metrics.json',metrics)
        write(summary/tag(ratio)/'metrics.json',metrics)
        if not args.smoke_test:update_report(args.run,model_name)
        progress(dict(event='complete',target_savings=ratio,
                      actual_savings=result['actual_savings'],quality_accepted=result['quality_accepted']))
        handler.close();logger.removeHandler(handler)
        del model
        if device.type=='cuda':torch.cuda.empty_cache()
    return 0


if __name__=='__main__':main()

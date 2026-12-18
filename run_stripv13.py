"""Separate V13 entry point: GISP zero-shot evaluation plus optional accel kernels."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
from methods.stripv13.stripv13_eval import Loader, evaluate, task_for, CACHE, TASKS

METHODS=['ratio','activation','semantic','sensitivity','baseline4bit','baseline8bit','baselinebf16']

class CalibrationModel(nn.Module):
    def __init__(self,backbone):
        super().__init__();self.backbone=backbone;self.config=backbone.config
    def forward(self,input_ids,attention_mask,**kwargs):
        return self.backbone.model(input_ids=input_ids,attention_mask=attention_mask,use_cache=False,return_dict=True)


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(path)


def calibration(task,tokenizer,size,seed,max_length):
    docs=task.training_docs().shuffle(seed=seed).select(range(size))
    records=[]
    for doc in docs:
        req=task.construct_requests(doc,task.fewshot_context(doc,0),metadata=('calibration',0,1))
        gold=task.doc_to_text(doc) if task.multiple_input else task.doc_to_target(doc)
        if isinstance(gold,str):
            options=task.doc_to_choice(doc);gold=options.index(gold) if gold in options else int(gold)
        context,continuation=req[int(gold)].args
        # Calibration uses teacher-forced correct continuations; it is never an evaluation input.
        ids=tokenizer(context+continuation,add_special_tokens=False)['input_ids'][-max_length:]
        records.append(dict(input_ids=ids,attention_mask=[1]*len(ids)))
    def collate(rows):return tokenizer.pad(rows,return_tensors='pt')
    return DataLoader(records,batch_size=1,collate_fn=collate)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True);p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--method',choices=METHODS,required=True);p.add_argument('--ratio',type=float,default=.5)
    p.add_argument('--run',required=True);p.add_argument('--batch',type=int,default=1)
    p.add_argument('--no-accel',action='store_true')
    p.add_argument('--attention-prune-fraction',type=float,default=0.)
    p.add_argument('--w4-backend',choices=['tile_dequant','group_dot','group_dot_fused_add'],default='tile_dequant')
    opts=p.parse_args();set_seed(25252)
    if not 0<=opts.attention_prune_fraction<1:p.error('Invalid attention pruning fraction')
    if opts.attention_prune_fraction and opts.method!='ratio':p.error('Attention pruning currently requires the ratio MLP method')
    if opts.w4_backend!='tile_dequant' and opts.method not in ('ratio','baseline4bit'):p.error('Group-dot backends support ratio and baseline4bit methods')
    name=opts.model.split('/')[-1]
    method=f'ratio_{opts.ratio:g}' if opts.method=='ratio' else opts.method
    if opts.attention_prune_fraction:method+=f'_attn_prune_{opts.attention_prune_fraction:g}_{opts.w4_backend}'
    elif opts.w4_backend!='tile_dequant':method+='_'+opts.w4_backend
    out=Path('outputs/stripv13')/name/opts.task/method/opts.run
    logs=Path('logs/stripv13')/name/opts.task/method/opts.run
    out.mkdir(parents=True,exist_ok=True);logs.mkdir(parents=True,exist_ok=True)
    config=dict(version='v13',run=opts.run,model=opts.model,task=opts.task,method=opts.method,
        int4_fraction=opts.ratio if opts.method=='ratio' else None,zero_shot=True,
        attention_prune_fraction=opts.attention_prune_fraction,w4_backend=opts.w4_backend,
        evaluator='GISP local lm-eval 0.4.2',accel=not opts.no_accel,
        calibration='Seeded training documents, teacher-forced correct GISP continuation; no evaluation documents',
        changes='GISP datasets/prompts/tokenization/continuation scoring; accel inference; V11/V12 allocation policies reused',
        primary_metric='acc_norm' if opts.task=='hellaswag' else 'acc')
    write(out/'run_config.json',config);write(logs/'run_config.json',config)
    print(json.dumps(config,indent=2),flush=True)
    tokenizer=AutoTokenizer.from_pretrained(opts.model,cache_dir=str(CACHE),local_files_only=True)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side='left'
    official=Loader(opts.task,tokenizer,opts.batch)
    official.accel=not opts.no_accel
    official.w4_backend=opts.w4_backend
    base=AutoModelForCausalLM.from_pretrained(opts.model,cache_dir=str(CACHE),local_files_only=True,
        torch_dtype=torch.bfloat16).requires_grad_(False).cuda().eval()
    base.config.use_cache=False
    model=CalibrationModel(base)
    if opts.method.startswith('baseline'):
        from mlp_baselines import convert
        convert(base,opts.method)
        score,_=evaluate(model,official,base.device)
        result={**config,**score}
    else:
        import run_reasoning
        mode='stripv11' if opts.method=='ratio' else 'stripv12_'+opts.method
        argv=['--mode',mode,'--task_name',opts.task,'--model_name_or_path',opts.model,
            '--cache_dir',str(CACHE),'--torch_dtype','bfloat16','--output_dir',str(out),'--log_dir',str(logs),
            '--statistics_dir',str(out),'--version','v13','--seed','25252','--skip_plot',
            '--per_device_eval_batch_size',str(opts.batch)]
        if opts.method=='ratio':argv+=['--stripv11_global_int4_fraction',str(opts.ratio),
            '--stripv11_round_global_budget','--stripv11_final_eval_only']
        else:argv+=['--stripv12_run',opts.run]
        args=run_reasoning.parse_args(argv)
        args.experiment_version='v13'
        from mlp_baselines import LENGTH
        guide=calibration(official.task,tokenizer,16,25252,LENGTH[opts.task])
        from core.strip_common import make_logger
        logger=make_logger(args,mode='stripv13')
        logger.info(json.dumps(config,indent=2))
        if opts.attention_prune_fraction:
            def before_final(current):
                if getattr(official,'attention_pruning',None) is None:
                    from methods.stripv13.stripv13_attention import prune
                    official.attention_pruning=prune(current,guide,tokenizer,opts.attention_prune_fraction,out)
            official.before_evaluate=before_final
        if opts.method=='ratio':
            import methods.stripv11.stripv11_runtime as runtime
            train=official.task.training_docs().shuffle(seed=25252)
            search=Loader(opts.task,tokenizer,opts.batch,role='search',size=512)
            verify=Loader(opts.task,tokenizer,opts.batch,role='verify',size=128)
            search.dataset=train.select(range(16,528));verify.dataset=train.select(range(528,656))
            search.accel=verify.accel=not opts.no_accel
            search.w4_backend=verify.w4_backend=opts.w4_backend
            result=runtime.run(model,guide,official,args,logger,search_loader=search,verify_loader=verify,
                evaluator=evaluate,tokenizer=tokenizer)
            if getattr(official,'attention_pruning',None) is not None:
                result.update(attention_pruning=official.attention_pruning,attention_unchanged=False)
                result['selected'].update(attention_modified=True)
            result.update(version='v13',mode='stripv13',allocation_algorithm='V11 global adaptive channel allocation',
                packed_kernel='accel during evaluation; reference during calibration')
            write(out/'allocation_metrics.json',result)
            (out/'stripv11_metrics.json').unlink(missing_ok=True)
            result={**config,**result['selected'],'allocation_budget':result['global_int4_allocation']}
        else:
            import methods.stripv12.stripv12_runtime as runtime
            runtime.evaluate=evaluate
            result=runtime.run(model,guide,official,args,logger,tokenizer=tokenizer,symbols=list('ABCDE'))
            result.update(config)
    result.update(version='v13',mode='stripv13',run=opts.run,method=opts.method,model=opts.model,task=opts.task)
    if getattr(official,'attention_pruning',None) is not None:
        result['attention_pruning']=official.attention_pruning
        result['attention_unchanged']=False
        result['attention_modified']=True
    from methods.stripv11.stripv11_layers import tensor_bytes
    result.setdefault('model_tensor_bytes',tensor_bytes(base))
    write(out/'metrics.json',result)
    with (out/'predictions.jsonl').open('w') as f:
        for row in official.last_predictions: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    write(logs/'metrics.json',result)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()

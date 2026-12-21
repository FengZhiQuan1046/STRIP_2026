"""GPU0 exact-mask zero baseline using completed INT2 V15.1 memberships."""
import argparse,hashlib,json,os,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
from methods.stripv14.evaluation import TASKS,CACHE,Loader,evaluate
from methods.stripv15_1_zero.runtime import apply_zero,ALGORITHM,FRACTION_ALGORITHM,select_parameter_fraction
from run_stripv15_1 import write,protected_digest

ROOT=Path(__file__).resolve().parent
SOURCE_RUN='v15_1_qwen3_4b_gpu1_20261219_1358'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',default='v15_1_zero_qwen3_4b_gpu0_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    p.add_argument('--source-run',default=SOURCE_RUN);p.add_argument('--batch',type=int,default=4)
    p.add_argument('--match-parameter-fraction',action='store_true',help='Make selected full-model parameter fractions equal 0.2/0.3/0.4/0.5 within one MLP channel')
    p.add_argument('--resume',action='store_true');args=p.parse_args()
    os.chdir(ROOT);set_seed(0);torch.set_num_threads(4)
    source_root=Path('logs/summaries/stripv15_1/Qwen3-4B')/args.source_run
    source=json.loads((source_root/'status.json').read_text())
    if source['model']!='Qwen/Qwen3-4B' or source.get('bits',2)!=2:raise ValueError('Expected source Qwen3-4B INT2 V15.1 run')
    tasks=source['config']['tasks'];ratios=source['config']['savings']
    plans={}
    for task in tasks:
        for ratio in ratios:
            key=f'{task}/{ratio}';row=source['models'][key]
            if row['status']!='complete':raise ValueError('Source result incomplete: '+key)
            path=Path('outputs/stripv15_1/Qwen3-4B')/task/f'save_{ratio:g}'/row['run']/'compression.json'
            plan=json.loads(path.read_text())
            if plan['algorithm']!='mlp_channel_int2_deu_dataset_kl_v1':raise ValueError('Source algorithm mismatch')
            plans[key]=(path,plan)
    summary=Path('logs/summaries/stripv15_1_zero/Qwen3-4B')/args.run;summary.mkdir(parents=True,exist_ok=args.resume)
    out=Path('outputs/stripv15_1_zero/Qwen3-4B')/args.run
    artifacts=Path('npz_artifacts/stripv15_1_zero/Qwen3-4B')/args.run;artifacts.mkdir(parents=True,exist_ok=args.resume)
    report=Path('docs/reports')/(args.run+'.md')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
    snapshot=summary/'recoveries'/stamp if args.resume else summary
    files=[Path(__file__),Path('methods/stripv15_1_zero/runtime.py'),Path('run_stripv15_1.py'),
        Path('methods/stripv14/evaluation.py'),Path('methods/stripv13/stripv13_eval.py')]
    write(snapshot/'source_fingerprint.json',{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    for f in files:
        target=snapshot/'source_snapshot'/(f.relative_to(ROOT) if f.is_absolute() else f)
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(f.read_bytes())
    state=dict(algorithm=FRACTION_ALGORITHM if args.match_parameter_fraction else ALGORITHM,run=args.run,model=source['model'],source_run=args.source_run,config=vars(args),
        status='preparing',models={},source_status_sha256=hashlib.sha256((source_root/'status.json').read_bytes()).hexdigest())
    if args.resume:
        state=json.loads((summary/'status.json').read_text())
        if state['source_run']!=args.source_run or state['config']['batch']!=args.batch or state['config'].get('match_parameter_fraction',False)!=args.match_parameter_fraction:raise ValueError('Resume config mismatch')
        state.pop('error',None)
    def persist():
        write(summary/'status.json',state)
        title='V15.1 parameter-fraction-matched zero experiment' if args.match_parameter_fraction else 'V15.1 exact-mask zero ablation'
        description='Select nested subsets of the original V15.1 masks using the same saved channel-score order. Scale per-layer counts to reach the requested fraction of all model weights, then zero Gate/Up rows and Down columns in fresh BF16 weights. No new ranking, reconstruction fit or calibration search is performed.' if args.match_parameter_fraction else 'For each dataset and source saving target, set exactly the source-selected Gate/Up rows and Down columns to zero in fresh BF16 weights. No reranking, quantization, reconstruction fit, or calibration search is performed. Attention and all other weights retain their original values.'
        budget_note='**Targets 0.2/0.3/0.4/0.5 are selected weight counts divided by the original full-model weight count, including unchanged Attention, embeddings, norms and LM head, with tied parameters counted once. Whole-channel selection rounds upward by less than one channel. Dense BF16 storage remains unchanged.**' if args.match_parameter_fraction else '**The 0.2/0.3/0.4/0.5 labels are the original INT2 storage targets, not this ablation\'s storage savings or pruning fractions. Dense BF16 storage is unchanged; selected and newly zeroed parameter fractions are reported separately.**'
        target_label='Target model weight fraction' if args.match_parameter_fraction else 'Source INT2 target'
        lines=[f'# {title}','',f"Status: {state['status']}",'',
            f'Backbone: Qwen/Qwen3-4B. GPU: 0. Source INT2 run: `{args.source_run}`.','',
            description,'',budget_note,'',
            f"Latest progress: {json.dumps(state.get('progress',{}))}",'',
            '## Target-task results','',
            f'| Mask dataset | {target_label} | Selected model weight fraction | Zero accuracy | Zero accuracy normalized | State |',
            '| --- | --- | --- | --- | --- | --- |']
        for task in tasks:
            for ratio in ratios:
                key=f'{task}/{ratio}';row=state['models'].get(key,{});score=row.get('datasets',{}).get(task,{})
                lines.append(f"| {task} | {ratio:.2f} | {row.get('budget',{}).get('selected_whole_model_weight_fraction','')} | {score.get('acc','')} | {score.get('acc_norm','')} | {row.get('status','pending')} |")
        lines+=['','## Transfer results','',f'| Mask dataset | {target_label} | Evaluation dataset | Zero accuracy | Zero accuracy normalized |','| --- | --- | --- | --- | --- |']
        for key,row in state['models'].items():
            for task,score in row.get('datasets',{}).items():
                if task==row['task']:continue
                lines.append(f"| {row['task']} | {row['source_target']} | {task} | {score.get('acc','')} | {score.get('acc_norm','')} |")
        lines+=['','## Reproducibility','',
            'Every model starts from the original BF16 checkpoint. The exact source compression JSON, sorted channel masks, canonical membership hash, selected weight counts, newly introduced zero counts, and non-MLP tensor checks are retained. Zero models can be reconstructed from the source backbone and memberships without storing redundant dense checkpoints. Official evaluation uses the same complete-answer likelihood protocol, task definitions, source requests, splits and sample counts as the INT2 run. Target-task evaluation precedes transfer evaluation. Pending or failed entries are not scores.']
        report.parent.mkdir(parents=True,exist_ok=True);report.write_text('\n'.join(lines)+'\n')
    def emit(**event):
        event['time']=time.strftime('%Y-%m-%d %H:%M:%S');print(json.dumps(event),flush=True)
        with (summary/'progress.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        state['progress']=event;persist()
    persist()
    try:
        tokenizer=AutoTokenizer.from_pretrained(source['model'],cache_dir=str(CACHE),local_files_only=True)
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        for task in tasks:
            for ratio in ratios:
                key=f'{task}/{ratio}'
                if state['models'].get(key,{}).get('status')=='complete':continue
                state.update(status='loading_fresh_bf16',task=task,source_target=ratio);emit(event='load_model',task=task,source_target=ratio)
                model=AutoModelForCausalLM.from_pretrained(source['model'],cache_dir=str(CACHE),local_files_only=True,
                    torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
                model.config.use_cache=False;original=protected_digest(model);attention=[l.self_attn for l in model.model.layers]
                path,plan=plans[key];memberships=plan['memberships'];selection=None
                if args.match_parameter_fraction:
                    directory=Path('npz_artifacts/stripv15_1/Qwen3-4B')/args.source_run/task/f'save_{ratio:g}'
                    memberships,selection=select_parameter_fraction(model,memberships,directory,ratio)
                budget=apply_zero(model,memberships)
                if selection is not None:
                    if budget['selected_weight_count']!=selection['selected_weight_count']:raise AssertionError('Actual zero mask misses selected weight target')
                    budget.update(algorithm=FRACTION_ALGORITHM,requested_model_weight_fraction=ratio,
                        rounding_tolerance_fraction=selection['rounding_tolerance_fraction'])
                if protected_digest(model)!=original or any(l.self_attn is not a for l,a in zip(model.model.layers,attention)):
                    raise AssertionError('Non-MLP state changed')
                del attention
                tag=f'target_fraction_{ratio:g}' if args.match_parameter_fraction else f'source_save_{ratio:g}'
                dest=out/task/tag;dest.mkdir(parents=True,exist_ok=args.resume)
                write(dest/'zero_budget.json',budget)
                (dest/'source_compression.json').write_bytes(path.read_bytes())
                mask=artifacts/task/f'{tag}.npz';mask.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(mask,**{f"layer_{r['layer']}":np.asarray(sorted(r['indices']),dtype=np.int32) for r in memberships})
                if selection is not None:write(dest/'parameter_fraction_selection.json',selection)
                provenance=dict(source_run=args.source_run,source_compression=str(path),
                    source_compression_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),membership_sha256=budget['membership_sha256'],
                    source_target=ratio,source_actual_savings=plan['actual_savings'],non_mlp_sha256=original,mask_artifact=str(mask))
                write(dest/'provenance.json',provenance)
                row=state['models'].setdefault(key,dict(task=task,source_target=ratio,budget=budget,datasets={}))
                if row['budget']['membership_sha256']!=budget['membership_sha256']:raise ValueError('Resume mask changed')
                row['status']='evaluating';state['status']='evaluating';persist()
                for eval_task in [task,*[t for t in TASKS if t!=task]]:
                    if eval_task in row['datasets']:continue
                    emit(event='evaluate_task',mask_dataset=task,source_target=ratio,evaluation_task=eval_task)
                    batch=args.batch
                    while True:
                        loader=Loader(eval_task,tokenizer,batch=batch);loader.collect_resources=True
                        try:
                            with torch.no_grad():score,_=evaluate(model,loader,'cuda')
                            break
                        except torch.cuda.OutOfMemoryError:
                            if batch==1:raise
                            batch=max(1,batch//2);torch.cuda.empty_cache()
                    ref=source['models'][key]['datasets'][eval_task]
                    for field in ('request_sha256','samples','dataset_split','source_task_yaml_sha256','evaluation_protocol'):
                        if score.get(field)!=ref.get(field):raise ValueError(f'Evaluation differs from source: {eval_task}/{field}')
                    row['datasets'][eval_task]=score
                    write(dest/eval_task/'metrics.json',score)
                    with (dest/eval_task/'predictions.jsonl').open('w') as f:
                        for prediction in loader.last_predictions:f.write(json.dumps(prediction)+'\n')
                    write(dest/'metrics.json',row);persist()
                row['status']='complete';write(dest/'metrics.json',row);persist()
                del model;torch.cuda.empty_cache()
        state['status']='complete';persist();emit(event='complete')
    except Exception as exc:
        state.update(status='failed',error=repr(exc));persist();raise

if __name__=='__main__':main()

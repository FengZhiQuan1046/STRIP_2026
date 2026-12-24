"""V17 INT4 initialization and progressive INT1 reasoning at average-bit targets."""
import argparse
import copy
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
from methods.stripv14.evaluation import Loader,TASKS,CACHE,evaluate
from methods.stripv14.runtime import sections
from methods.stripv17 import ALGORITHM
from methods.stripv17.data import prepare
from methods.stripv17.statistics import decompose,original_targets
from methods.stripv17.runtime import Settings,compress,choice_kl
from methods.stripv17.lowbit import (FORMAT,PROJECTIONS,initialize,protected_digest,restore_checkpoint,
                                    nonpersistent_buffers,geometry)
from methods.stripv17.plotting import plot_allocation
from run_stripv15_1 import write,cpu_state_dict,save_checkpoint

ROOT=Path(__file__).resolve().parent
FAMILY='stripv17_int4_int1'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',default='v17_int4_int1_qwen3_4b_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    p.add_argument('--avg-bits',nargs='+',type=float,default=[3.,2.])
    p.add_argument('--budget-mode',choices=('nominal_quantized','effective_model'),default='nominal_quantized')
    p.add_argument('--tasks',nargs='+',choices=list(TASKS),default=list(TASKS))
    p.add_argument('--rounds',type=int,default=32);p.add_argument('--score-batch',type=int,default=8)
    p.add_argument('--tokens-per-task',type=int,default=64000);p.add_argument('--selection-options',type=int,default=64)
    p.add_argument('--rank',type=int,default=128);p.add_argument('--batch',type=int,default=4)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--resume',action='store_true')
    args=p.parse_args();os.chdir(ROOT);set_seed(args.seed);torch.set_num_threads(4)
    if len(set(args.tasks))!=len(args.tasks) or len(set(args.avg_bits))!=len(args.avg_bits):p.error('Tasks and targets must be unique')
    for target in args.avg_bits:Settings(target,args.budget_mode,rounds=args.rounds,score_batch=args.score_batch).validate()
    summary=Path('logs/summaries')/FAMILY/'Qwen3-4B'/args.run
    artifacts=Path('npz_artifacts')/FAMILY/'Qwen3-4B'/args.run
    summary.mkdir(parents=True,exist_ok=args.resume);artifacts.mkdir(parents=True,exist_ok=args.resume)
    report=Path('docs/reports')/(args.run+'.md')
    sources=[Path(__file__),Path('run_stripv15_1.py'),Path('version_record/ver17.md'),
             *sorted(Path('methods/stripv17').glob('*.py')),*sorted(Path('methods/stripv16').glob('*.py')),
             *sorted(Path('methods/stripv15_1').glob('*.py')),*sorted(Path('methods/stripv15_2').glob('*.py')),
             *sorted(Path('methods/stripv15_5').glob('*.py')),Path('methods/stripv15/data.py'),Path('methods/stripv15/runtime.py'),
             Path('methods/stripv11/stripv11_layers.py'),Path('core/lowbit.py'),Path('accel/lowbit.py'),Path('accel/v14_w4a16.py'),
             Path('methods/stripv14/evaluation.py'),Path('methods/stripv14/runtime.py'),Path('methods/stripv14/hybrid_policy.py'),
             Path('methods/stripv14/calibration.py'),Path('methods/stripv14/gisp_obqa.py'),Path('methods/stripv13/stripv13_eval.py')]
    fingerprints={str(s.relative_to(ROOT) if s.is_absolute() else s):hashlib.sha256(s.read_bytes()).hexdigest() for s in sources}
    state=dict(version='stripv17',algorithm=ALGORITHM,quantization_format=FORMAT,model='Qwen/Qwen3-4B',
               run=args.run,config=vars(args),status='preparing',models={},initial_int4=dict(datasets={}))
    if args.resume:
        state=json.loads((summary/'status.json').read_text())
        if json.loads((summary/'source_fingerprint.json').read_text())!=fingerprints:raise ValueError('V17 resume source mismatch')
        if {k:v for k,v in state['config'].items() if k!='resume'}!={k:v for k,v in vars(args).items() if k!='resume'}:raise ValueError('V17 resume configuration mismatch')
        if state['algorithm']!=ALGORITHM:raise ValueError('V17 algorithm mismatch')
        state['status']='resuming';state.pop('error',None)
    else:
        write(summary/'source_fingerprint.json',fingerprints)
        for source in sources:
            rel=source.relative_to(ROOT) if source.is_absolute() else source
            dest=summary/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source.read_bytes())

    def persist():
        write(summary/'status.json',state)
        lines=['# STRIPv17: INT4 initialization with progressive INT1 reasoning','',f"Status: {state['status']}",'',
            f"Backbone: Qwen/Qwen3-4B. CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES','unset')}. Budget mode: {args.budget_mode}.",'',
            f"Current calibration task: {state.get('task','pending')}. Requested average bits: {state.get('target','pending')}.",
            f"Latest progress: {json.dumps(state.get('progress',{}))}",'',
            '## Target-task results','',
            '| Calibration task | Requested average bits | Nominal eligible bits | Effective model bits | INT1 weight fraction | Accuracy | Accuracy normalized | State |',
            '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for task in args.tasks:
            for target in args.avg_bits:
                row=state['models'].get(f'{task}/{target:g}',{});score=row.get('datasets',{}).get(task,{})
                lines.append(f"| {task} | {target:g} | {row.get('nominal_avg_bits','')} | {row.get('effective_model_bits','')} | {row.get('binary_weight_fraction','')} | {score.get('acc','')} | {score.get('acc_norm','')} | {row.get('status','pending')} |")
        lines+=['','## All-INT4 baseline','',
                'All eligible decoder weights are INT4; embeddings, tied LM head and norms retain native precision. This control is shared across tasks.','',
                '| Evaluation task | Accuracy | Accuracy normalized |','| --- | --- | --- |']
        for task in TASKS:
            score=state['initial_int4']['datasets'].get(task,{})
            lines.append(f"| {task} | {score.get('acc','')} | {score.get('acc_norm','')} |")
        lines+=['','## Transfer results','',
            '| Calibration task | Requested average bits | Evaluation task | Accuracy | Accuracy normalized |','| --- | --- | --- | --- | --- |']
        for row in state['models'].values():
            for task,score in row.get('datasets',{}).items():
                if task!=row['task']:lines.append(f"| {row['task']} | {row['requested_avg_bits']:g} | {task} | {score.get('acc','')} | {score.get('acc_norm','')} |")
        lines+=['','## Storage and diagnostics','',
            '| Calibration task | Requested average bits | Serialized model bits | Saving from BF16 | Initial INT4 KL | Final KL | Importance rounds |',
            '| --- | --- | --- | --- | --- | --- | --- |']
        for row in state['models'].values():
            lines.append(f"| {row['task']} | {row['requested_avg_bits']:g} | {row.get('serialized_model_bits','')} | {row.get('actual_savings','')} | {row.get('initial_kl','')} | {row.get('final_kl','')} | {row.get('importance_refreshes','')} |")
        lines+=['','## Protocol','',
            'Default nominal_quantized targets average code bits over Gate/Up/Down/Q/K/V/O weights only. A 3-bit target converts about one third of these scalar weights to INT1; a 2-bit target converts about two thirds. Targets are not BF16 storage-saving ratios. Effective model bits separately include all registered tensors, scales, padding, indices, embeddings, tied LM head and norms; serialization is measured separately. Effective-model budget mode, when explicitly selected, uses actual whole-model bits instead.','',
            f'Fresh all-INT4 initialization for each task/target. {args.rounds} rounds with uniform counts across layers and common family progress. Calibration: up to {args.tokens_per_task} training-side tokens per task, complete-question fit/selection split, one deterministic answer-prediction position per fit option; original Down/O rank-{args.rank} SVD, seed {args.seed}. All current activations, task-margin gradients and DEU relevance are refreshed. The score is output squared error plus hidden-width-scaled DEU-weighted error, without a separate gradient-direction term. Backward computes frozen activation-input derivatives through both INT4 and INT1 branches. No weights/scales are trained.','',
            'Score actual INT4-to-INT1 perturbations, not BF16-to-INT1 errors. QK uses cached analytic native norm/RoPE/softmax first-order derivatives; VO retains its bilinear term. Both selected INT1 and complementary INT4 Down/O branches can regroup during deployment. Individual-candidate scores use the stated original-order proxy, not exact joint-package costs. Shared capture preserves the V16.2 model-pass budget. There are no candidate model/Attention forwards, extra backward passes, soft bounds, inter-layer adaptive quotas or KL acceptance gates.','',
            'Both precision branches are packed directly from original BF16 masters, which are calibration-only and excluded from deployment. Group size 64; FP32 scales; INT4 uses signed -7 through 7 and maximum-absolute scale divided by seven; INT1 uses sign and mean-absolute padded-group scale. Full groups cost 4.5 and 1.5 effective bits before other overhead. Activations remain BF16 and native FP32 RoPE state is preserved.','',
            'Save source/data hashes, all per-round rankings and byte/precision scans, gradient fingerprints and committed checkpoints. Reload packed final checkpoints with exact probe-output, protected-state, precision and byte verification before official evaluation. Zero-shot continuation likelihoods use established splits and no chat template; BoolQ includes the passage. Store accuracy and accuracy normalized. Transfer results never select masks; incomplete entries are not results. Only ARC-C allocation figures are exported.']
        if state.get('error'):lines+=['',f"Error: `{state['error']}`"]
        report.parent.mkdir(parents=True,exist_ok=True);report.write_text('\n'.join(lines)+'\n')

    def emit(**event):
        event['time']=time.strftime('%Y-%m-%d %H:%M:%S');print(json.dumps(event,allow_nan=False),flush=True)
        with (summary/'progress.jsonl').open('a') as handle:handle.write(json.dumps(event,allow_nan=False)+'\n')
        state['progress']=event;persist()

    def load():
        model=AutoModelForCausalLM.from_pretrained(state['model'],cache_dir=str(CACHE),local_files_only=True,
              torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
        model.config.use_cache=False;return model

    def payload(model,**extra):
        return dict(algorithm=ALGORITHM,quantization_format=FORMAT,model=state['model'],model_config=model.config.to_dict(),
                    state_dict=cpu_state_dict(model),group_size=64,source_fingerprints=fingerprints,
                    nonpersistent_buffers=nonpersistent_buffers(model),**extra)

    def evaluate_into(model,row,task,dest):
        batch=args.batch
        while True:
            loader=Loader(task,tokenizer,batch=batch);loader.collect_resources=True
            try:
                with torch.no_grad():score,_=evaluate(model,loader,'cuda')
                break
            except torch.cuda.OutOfMemoryError:
                if batch==1:raise
                batch=max(1,batch//2);torch.cuda.empty_cache()
        row['datasets'][task]=score;write(dest/task/'metrics.json',score)
        with (dest/task/'predictions.jsonl').open('w') as handle:
            for prediction in loader.last_predictions:handle.write(json.dumps(prediction)+'\n')
        persist()

    persist()
    try:
        tokenizer=AutoTokenizer.from_pretrained(state['model'],cache_dir=str(CACHE),local_files_only=True)
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        for task in args.tasks:
            if all(state['models'].get(f'{task}/{b:g}',{}).get('status')=='complete' for b in args.avg_bits):continue
            state.update(task=task,target=None,status='preparing_dataset');persist()
            guide,manifest=prepare(tokenizer,task,args.tokens_per_task,args.seed,args.selection_options)
            manifest_path=summary/task/'data_manifest.json'
            if args.resume and manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:raise ValueError('V17 calibration changed')
            write(manifest_path,manifest)
            torch.save(dict(records=guide.records,metadata=guide.option_metadata,fit_count=guide.fit_count),artifacts/f'{task}_data.pt')
            model=load();original_digest=protected_digest(model)
            write(summary/'original_model_config.json',model.config.to_dict())
            state['model_revision']=getattr(model.config,'_commit_hash',None)
            state['status']='svd';persist();factors=decompose(model,artifacts/'svd',args.rank,args.seed,emit)
            teacher_cache=artifacts/f'{task}_original_targets.pt'
            if args.resume and teacher_cache.exists():teacher=torch.load(teacher_cache,weights_only=True)
            else:
                state['status']='original_teacher_targets';persist();teacher=original_targets(model,guide,emit);torch.save(teacher,teacher_cache)
            if state['initial_int4'].get('status')!='complete':
                state['status']='int4_baseline';persist()
                control=Path('outputs')/FAMILY/'Qwen3-4B'/'int4_baseline'/args.run
                control.mkdir(parents=True,exist_ok=True)
                source=[dict(mlp=copy.deepcopy(l.mlp).cpu(),attention={n:copy.deepcopy(getattr(l.self_attn,n)).cpu() for n in PROJECTIONS}) for l in model.model.layers]
                parameters=sum(p.numel() for p in model.parameters());initialize(model,source);del source
                if protected_digest(model)!=original_digest:raise AssertionError('INT4 initialization changed protected state')
                state['initial_int4'].update(registered_bytes=sections(model)['total_bytes'],effective_model_bits=8*sections(model)['total_bytes']/parameters)
                save_checkpoint(control/'model.pt',payload(model))
                probe=guide.records[guide.fit_count][0].cuda()
                with torch.no_grad():expected=model.model(input_ids=probe,use_cache=False).last_hidden_state.cpu()
                del model;torch.cuda.empty_cache();model=restore_checkpoint(control/'model.pt','cuda');model.config.use_cache=False
                with torch.no_grad():observed=model.model(input_ids=probe,use_cache=False).last_hidden_state.cpu()
                torch.testing.assert_close(expected,observed,rtol=0,atol=0)
                if protected_digest(model)!=original_digest:raise AssertionError('INT4 baseline reload changed protected state')
                for evaluation_task in TASKS:
                    if evaluation_task in state['initial_int4']['datasets']:continue
                    emit(event='evaluate_int4_baseline',evaluation_task=evaluation_task)
                    evaluate_into(model,state['initial_int4'],evaluation_task,control)
                state['initial_int4']['status']='complete';persist()
            del model;torch.cuda.empty_cache()
            for target in args.avg_bits:
                key=f'{task}/{target:g}'
                if state['models'].get(key,{}).get('status')=='complete':continue
                state.update(task=task,target=target,status='compressing');persist()
                run_id=f'{args.run}_{task}_avg_{target:g}'
                dest=Path('outputs')/FAMILY/'Qwen3-4B'/task/f'avg_{target:g}'/run_id
                store=artifacts/task/f'avg_{target:g}';dest.mkdir(parents=True,exist_ok=True);store.mkdir(parents=True,exist_ok=True)
                checkpoint=dest/'model.pt';latest=dest/'latest_round.pt'
                if args.resume and checkpoint.exists() and (dest/'compression.json').exists():
                    result=json.loads((dest/'compression.json').read_text());model=restore_checkpoint(checkpoint,'cuda');model.config.use_cache=False
                    row=state['models'][key]
                else:
                    model=load()
                    def save_scores(number,scores,metadata,scan):
                        directory=store/f'round_{number:02d}';directory.mkdir(parents=True,exist_ok=True)
                        torch.save(dict(scores=scores,metadata=metadata),directory/'current_importance.pt')
                        np.savez_compressed(directory/'precision_count_selection.npz',**scan);write(directory/'measurement.json',metadata)
                    def save_round(number,student,record,round_state):
                        write(store/f'round_{number:02d}'/'commit.json',record)
                        save_checkpoint(latest,payload(student,v17_state=round_state))
                    def save_layer(i,detail,membership):
                        write(dest/f'layer_{i}.json',detail)
                        np.savez_compressed(store/f'layer_{i}_membership.npz',**{f:np.asarray(membership[f],dtype=np.int32) for f in ('mlp','qk','vo')})
                    result=compress(model,guide,factors,teacher,Settings(target,args.budget_mode,rounds=args.rounds,score_batch=args.score_batch),emit,
                        save_scores,save_round,save_layer,resume_checkpoint=latest if args.resume and latest.exists() else None,expected_fingerprints=fingerprints)
                    if protected_digest(model)!=original_digest:raise AssertionError('V17 changed protected state')
                    if task=='arcc':plot_allocation(result,store/'figures')
                    row={k:result[k] for k in ('nominal_avg_bits','effective_model_bits','binary_weight_fraction','actual_savings','initial_kl','final_kl','importance_refreshes')}
                    row.update(task=task,run=run_id,requested_avg_bits=target,status='saving_checkpoint',datasets={})
                    state['models'][key]=row;write(dest/'compression.json',result);persist()
                    save_checkpoint(checkpoint,payload(model))
                    probe=guide.records[guide.fit_count][0].cuda()
                    with torch.no_grad():expected=model.model(input_ids=probe,use_cache=False).last_hidden_state.cpu()
                    del model;torch.cuda.empty_cache();model=restore_checkpoint(checkpoint,'cuda');model.config.use_cache=False
                    with torch.no_grad():observed=model.model(input_ids=probe,use_cache=False).last_hidden_state.cpu()
                    torch.testing.assert_close(expected,observed,rtol=0,atol=0)
                if protected_digest(model)!=original_digest:raise AssertionError('V17 reload changed protected state')
                if sections(model)['total_bytes']!=result['after']['total_bytes']:raise AssertionError('V17 reload changed bytes')
                geo=geometry(model.config)
                p1=sum(3*geo['hidden']*l.mlp.selected_indices.numel()+(geo['repeat']+1)*geo['hidden']*(l.self_attn.v17_qk_indices.numel()+l.self_attn.v17_vo_indices.numel()) for l in model.model.layers)
                nominal=4-3*p1/result['eligible_weight_count']
                if abs(nominal-result['nominal_avg_bits'])>1e-12:raise AssertionError('V17 reload changed nominal precision')
                reloaded_kl=choice_kl(model,guide,teacher)
                if abs(reloaded_kl-result['final_kl'])>1e-7:raise AssertionError('V17 reload changed KL')
                row.update(checkpoint_reload_verified=True,reloaded_kl=reloaded_kl,checkpoint_bytes=checkpoint.stat().st_size)
                row['serialized_model_bits']=8*row['checkpoint_bytes']/result['original_parameter_count']
                if args.budget_mode=='effective_model' and not target-.02<=row['serialized_model_bits']<=target:raise AssertionError('V17 serialized effective-bit budget missed')
                emit(event='checkpoint_integrity_verified',task=task,target_avg_bits=target,nominal_avg_bits=nominal,
                     effective_model_bits=result['effective_model_bits'],serialized_model_bits=row['serialized_model_bits'])
                if latest.exists():latest.unlink()
                row['status']='evaluating';state['status']='evaluating';persist()
                for evaluation_task in [task,*[t for t in TASKS if t!=task]]:
                    if evaluation_task in row['datasets']:continue
                    emit(event='evaluate_task',calibration_task=task,target_avg_bits=target,evaluation_task=evaluation_task)
                    evaluate_into(model,row,evaluation_task,dest)
                row['status']='complete';write(dest/'metrics.json',row);persist();del model;torch.cuda.empty_cache()
            del teacher,guide
        state['status']='complete';persist()
    except BaseException as exc:
        state.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc));persist();raise


if __name__=='__main__':main()

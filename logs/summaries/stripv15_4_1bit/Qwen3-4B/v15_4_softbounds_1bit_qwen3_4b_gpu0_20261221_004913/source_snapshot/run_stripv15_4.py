"""Global V15.4 reasoning sweep with live English reports."""
import argparse,hashlib,json,os,time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
from methods.stripv14.evaluation import Loader,TASKS,CACHE,evaluate
from methods.stripv15_4.data import prepare
from methods.stripv15_4.scoring import decompose,teacher_statistics,score_all
from methods.stripv15_4.runtime import Settings,compress,ALGORITHM,algorithm,restore_checkpoint,nonpersistent_buffers,choice_kl
from run_stripv15_1 import write,protected_digest,cpu_state_dict,save_checkpoint,compact_checkpoint
from methods.stripv15_4.plotting import plot_allocation
from methods.stripv14.runtime import sections

def validate_statistics_source(run,args):
    family='stripv15_2_1bit' if args.bits==1 else 'stripv15_2_2bit'
    summary=Path('logs/summaries')/family/'Qwen3-4B'/run
    artifacts=Path('npz_artifacts')/family/'Qwen3-4B'/run
    source=json.loads((summary/'status.json').read_text())
    if source['model']!='Qwen/Qwen3-4B':raise ValueError('Shared backbone mismatch')
    for key in ('tokens_per_task','selection_options','rank','seed','bits'):
        if source['config'][key]!=getattr(args,key):raise ValueError('Shared statistic configuration mismatch: '+key)
    fingerprints=json.loads((summary/'source_fingerprint.json').read_text())
    required=('methods/stripv15_2/scoring.py','methods/stripv15_2/data.py','methods/stripv15_1/deu.py',
        'methods/stripv15_1/data.py','methods/stripv15/data.py','core/lowbit.py')
    for name in required:
        if fingerprints.get(name)!=hashlib.sha256(Path(name).read_bytes()).hexdigest():raise ValueError('Shared extraction source changed: '+name)
    return summary,artifacts,source

ROOT=Path(__file__).resolve().parent
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default='v15_4_softbounds_1bit_qwen3_4b_gpu0_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    p.add_argument('--tasks',nargs='+',choices=list(TASKS),default=list(TASKS))
    p.add_argument('--savings',nargs='+',type=float,default=[.2,.3,.4,.5])
    p.add_argument('--tokens-per-task',type=int,default=64000);p.add_argument('--selection-options',type=int,default=64)
    p.add_argument('--rank',type=int,default=128);p.add_argument('--batch',type=int,default=4)
    p.add_argument('--bits',type=int,choices=(1,2),default=1)
    p.add_argument('--alpha',type=float,default=.25);p.add_argument('--eta',type=float,default=1.)
    p.add_argument('--solver-transfers',type=int,default=64)
    p.add_argument('--statistics-run',help='Reuse compatible V15.2 original-teacher statistics and RAW scores; memberships are always recomputed')
    p.add_argument('--seed',type=int,default=0);p.add_argument('--resume',action='store_true');args=p.parse_args()
    os.chdir(ROOT);set_seed(args.seed);torch.set_num_threads(4)
    if len(set(args.tasks))!=len(args.tasks) or len(set(args.savings))!=len(args.savings):p.error('Tasks and targets must be unique')
    family='stripv15_4_1bit' if args.bits==1 else 'stripv15_4_2bit'
    summary=Path('logs/summaries')/family/'Qwen3-4B'/args.run
    summary.mkdir(parents=True,exist_ok=args.resume)
    artifacts=Path('npz_artifacts')/family/'Qwen3-4B'/args.run;artifacts.mkdir(parents=True,exist_ok=args.resume)
    report=Path('docs/reports')/(args.run+'.md')
    sources=[Path(__file__),Path('run_stripv15_1.py'),*sorted(Path('methods/stripv15_4').glob('*.py')),*sorted(Path('methods/stripv15_3').glob('*.py')),*sorted(Path('methods/stripv15_2').glob('*.py')),*sorted(Path('methods/stripv15_1').glob('*.py')),Path('version_record/ver15.4.md'),Path('methods/stripv15/runtime.py'),
        Path('methods/stripv15/data.py'),Path('core/lowbit.py'),Path('accel/lowbit.py'),Path('methods/stripv14/hybrid_policy.py'),
        Path('methods/stripv14/evaluation.py'),Path('methods/stripv14/calibration.py'),Path('methods/stripv14/gisp_obqa.py'),Path('methods/stripv13/stripv13_eval.py')]
    fingerprints={str(s):hashlib.sha256(s.read_bytes()).hexdigest() for s in sources}
    recovery=datetime.now().strftime('%Y%m%d_%H%M%S') if args.resume else None
    snapshot=summary/'recoveries'/recovery if args.resume else summary
    write(snapshot/'source_fingerprint.json',fingerprints)
    for source in sources:
        relative=source.relative_to(ROOT) if source.is_absolute() else source
        dest=snapshot/'source_snapshot'/relative;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source.read_bytes())
    state=dict(version='stripv15.4',algorithm=algorithm(args.bits),bits=args.bits,model='Qwen/Qwen3-4B',run=args.run,config=vars(args),
        status='preparing',models={},scope='Main method, single calibration seed; cross-task evaluation included; research ablations are separate runs')
    if args.resume:
        state=json.loads((summary/'status.json').read_text())
        for key,value in vars(args).items():
            if key!='resume' and state['config'].get(key,2 if key=='bits' else None)!=value:raise ValueError('Resume configuration mismatch: '+key)
        write(snapshot/'previous_status.json',state)
        state.setdefault('recoveries',[]).append(dict(time=recovery,reason=state.get('error'),
            change='Resume V15.4 using saved original-teacher caches, layer-normalized scores, verified packed checkpoints and completed evaluation rows',
            source_fingerprint=str(snapshot/'source_fingerprint.json')))
        state.pop('error',None);state['status']='resuming'
    def persist():
        write(summary/'status.json',state)
        lines=[f'# STRIPv15.4 {args.bits}-bit dataset-conditioned reasoning experiment','',f"Status: {state['status']}",'',
            f'Backbone: Qwen/Qwen3-4B. GPU: 0. Global task/DEU-ranked MLP INT{args.bits}/BF16 allocation. Attention and activations remain BF16.','',
            f"Current calibration task: {state.get('task','pending')}. Current whole-model saving target: {state.get('saving','pending')}.",
            f"Latest progress: {json.dumps(state.get('progress',{}))}",'',
            '## Target-task results','',
            '| Calibration task | Requested saving | Actual saving | Accuracy | Accuracy normalized | Quality diagnostic | State |',
            '| --- | --- | --- | --- | --- | --- | --- |']
        for task in args.tasks:
            for ratio in args.savings:
                row=state['models'].get(f'{task}/{ratio}',{});score=row.get('datasets',{}).get(task,{})
                lines.append(f"| {task} | {ratio:.2f} | {row.get('actual_savings','')} | {score.get('acc','')} | {score.get('acc_norm','')} | {row.get('quality_accepted','')} | {row.get('status','pending')} |")
        lines+=['','## Transfer results','','| Calibration task | Saving | Evaluation task | Accuracy | Accuracy normalized |','| --- | --- | --- | --- | --- |']
        for key,row in state['models'].items():
            for task,score in row.get('datasets',{}).items():
                if task!=row['task']:lines.append(f"| {row['task']} | {row['requested_savings']} | {task} | {score.get('acc','')} | {score.get('acc_norm','')} |")
        lines+=['','## Allocation diagnostics','','| Calibration task | Saving | Initial KL | Final KL | Accepted exchanges | Plot |','| --- | --- | --- | --- | --- | --- |']
        for row in state['models'].values():
            figure=Path('../../npz_artifacts')/family/'Qwen3-4B'/args.run/row['task']/f"save_{row['requested_savings']:g}"/'figures/allocation.md'
            plot_link=f'[Allocation]({figure})' if row['task']=='arcc' else ''
            lines.append(f"| {row['task']} | {row['requested_savings']} | {row.get('initial_kl','')} | {row.get('final_kl','')} | {row.get('accepted_exchanges','')} | {plot_link} |")
        lines+=['','## Protocol','','64,000 training-side calibration tokens per task; identical complete-question fit/selection split to V15.1; up to 64 held-out option sequences for full-student teacher KL. Eight uniform causal token positions per fit option, shared across all layers. Full-question negative-margin gradients; signed perturbations summed across question options before squaring. Rank-128 Down SVD with 16 oversampling vectors, two power iterations, seed 0. V15.3 task/DEU scores and layer/global normalization are unchanged. Compute an exact-byte analytic reference separately for each requested saving target. Its MLP low-bit fraction determines soft lower/upper bounds using alpha=0.25. Redistribute 64-neuron blocks globally using score risk plus eta=1 squared-hinge penalties, at exactly fixed whole-model bytes. No prior-version memberships initialize the model. KL repair retains the same budget and accepts only raw KL reduction above 1e-6 nats AND reduction of the soft-penalized normalized KL objective. No refitting. Each target starts from fresh BF16 weights. Initial/final assignments, repair proposals and source snapshots are retained.','',
          'Targets are whole-model storage savings, not selected-weight fractions. Storage includes registered channel-index buffers. Serialized checkpoint sizes are checked separately against the requested whole-model saving tolerance. Pending, failed, or incomplete entries are not results. Cross-task scores do not select masks.']
        if args.bits==1:
            lines+=['','Quantization: one sign bit per weight; eight codes per byte; one FP32 mean-absolute-weight scale per group of 64 input weights; reconstruction levels are -scale and +scale. All-zero groups reconstruct to zero. Padding and scales are included in storage. Channel scores and selected Down-column groups are recomputed for 1-bit; no INT2 mask is reused.']
        lines+=['',f'Soft-bound parameters: alpha={args.alpha}, eta={args.eta}; count-solver accepted-transfer cap={args.solver_transfers}. Bounds depend on the requested total saving and exact quantization storage. Only ARC-C allocation figures are generated.']
        lines+=['','## Target-conditioned bounds','','| Calibration task | Target | Soft lower MLP fraction | Soft upper MLP fraction | Count transfers | Final soft penalty |','| --- | --- | --- | --- | --- | --- |']
        for row in state['models'].values():
            lines.append(f"| {row['task']} | {row['requested_savings']} | {row.get('soft_lower','')} | {row.get('soft_upper','')} | {row.get('count_transfers','')} | {row.get('soft_penalty','')} |")
        if args.statistics_run:lines+=['',f'Compatible original-teacher and raw-score cache source: `{args.statistics_run}`. Calibration manifests, token tensors, model revision and extraction-source fingerprints are checked before reuse. V15.4 scores and masks are recomputed; source memberships and official scores do not select the new student.']
        if state.get('recoveries'):
            lines+=['','## Recovery notes','']
            for entry in state['recoveries']:lines.append(f"- {entry['time']}: {entry['change']}. Previous stop: {entry.get('reason','unspecified')}.")
        report.parent.mkdir(parents=True,exist_ok=True);report.write_text('\n'.join(lines)+'\n')
    def emit(**event):
        event['time']=time.strftime('%Y-%m-%d %H:%M:%S');print(json.dumps(event,allow_nan=False),flush=True)
        with (summary/'progress.jsonl').open('a') as f:f.write(json.dumps(event,allow_nan=False)+'\n')
        state['progress']=event;persist()
    def load():
        return AutoModelForCausalLM.from_pretrained(state['model'],cache_dir=str(CACHE),local_files_only=True,
            torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
    persist()
    try:
        shared=validate_statistics_source(args.statistics_run,args) if args.statistics_run else None
        tokenizer=AutoTokenizer.from_pretrained(state['model'],cache_dir=str(CACHE),local_files_only=True)
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        for task in args.tasks:
            if all(state['models'].get(f'{task}/{r}',{}).get('status')=='complete' for r in args.savings):continue
            state.update(task=task,saving=None,status='preparing_dataset');persist()
            guide,manifest=prepare(tokenizer,task,args.tokens_per_task,args.seed,args.selection_options)
            existing_manifest=summary/task/'data_manifest.json'
            if args.resume and existing_manifest.exists():
                previous=json.loads(existing_manifest.read_text())
                if previous!=manifest:raise ValueError('Resume calibration manifest mismatch: '+task)
            write(summary/task/'data_manifest.json',manifest)
            torch.save(dict(records=guide.records,metadata=guide.option_metadata,fit_count=guide.fit_count),artifacts/f'{task}_data.pt')
            model=None
            teacher_directory=artifacts/task/'teacher'
            model=load();model.config.use_cache=False
            original_digest=protected_digest(model)
            state['model_revision']=getattr(model.config,'_commit_hash',None)
            write(summary/'original_model_config.json',model.config.to_dict())
            state['status']='svd';persist()
            factor_root=artifacts/'svd'
            raw_source=None
            if shared is not None:
                shared_summary,shared_artifacts,shared_state=shared
                if state['model_revision']!=shared_state.get('model_revision'):raise ValueError('Shared original model revision mismatch')
                candidate=shared_artifacts/'svd'
                if all((candidate/f'layer_{i}.pt').exists() for i in range(len(model.model.layers))):factor_root=candidate
            factors=decompose(model,factor_root,args.rank,args.seed,emit)
            state['status']='original_teacher_statistics';persist()
            if shared is not None and (shared_summary/task/'data_manifest.json').exists():
                reference=json.loads((shared_summary/task/'data_manifest.json').read_text())
                if reference!=manifest:raise ValueError('Shared original-teacher manifest mismatch: '+task)
                saved_data=torch.load(shared_artifacts/f'{task}_data.pt',weights_only=True)
                if saved_data['metadata']!=guide.option_metadata or saved_data['fit_count']!=guide.fit_count:raise ValueError('Shared fit/selection option ordering mismatch')
                if len(saved_data['records'])!=len(guide.records) or any(
                    positive_a!=positive_b or not torch.equal(ids_a,ids_b) or not torch.equal(labels_a,labels_b)
                    for (ids_a,labels_a,positive_a),(ids_b,labels_b,positive_b) in zip(saved_data['records'],guide.records)):
                    raise ValueError('Shared calibration token tensors mismatch')
                del saved_data
                candidate=shared_artifacts/task/'teacher'
                if (candidate/'complete.pt').exists() and all((candidate/f'layer_{i}.pt').exists() for i in range(len(model.model.layers))):
                    teacher_directory=candidate
                    raw_source=shared_artifacts/task/f'int{args.bits}_scores'
                    write(summary/task/'teacher_provenance.json',dict(source_run=args.statistics_run,teacher_directory=str(candidate),
                        raw_score_directory=str(raw_source),manifest_sha256=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest(),
                        validated_token_tensors=True,validated_extraction_sources=True,reused_memberships=False))
                    emit(event='reuse_compatible_v152_raw_statistics',task=task,source_run=args.statistics_run)
            teacher=teacher_statistics(model,guide,factors,teacher_directory,emit)
            state['status']='global_scoring';persist()
            statistics,normalizers=score_all(model,guide,factors,teacher,teacher_directory,artifacts/task/f'int{args.bits}_scores',args.bits,emit,raw_source=raw_source)
            write(summary/task/'score_normalizers.json',normalizers)
            for ratio in args.savings:
                if state['models'].get(f'{task}/{ratio}',{}).get('status')=='complete':continue
                state.update(saving=ratio,status='compressing');persist()
                run_id=f'{args.run}_{task}_save_{ratio:g}'
                dest=Path('outputs')/family/'Qwen3-4B'/task/f'save_{ratio:g}'/run_id
                dest.mkdir(parents=True,exist_ok=args.resume)
                store=artifacts/task/f'save_{ratio:g}';store.mkdir(parents=True,exist_ok=args.resume)
                checkpoint=dest/'model.pt'
                if args.resume and checkpoint.exists() and (dest/'compression.json').exists():
                    emit(event='resume_packed_checkpoint',task=task,saving=ratio)
                    compact_checkpoint(checkpoint)
                    result=json.loads((dest/'compression.json').read_text())
                    model=restore_checkpoint(checkpoint,'cuda');model.config.use_cache=False
                    row=state['models'].setdefault(f'{task}/{ratio}',dict(task=task,run=run_id,requested_savings=ratio,
                        actual_savings=result['actual_savings'],quality_accepted=result['quality_accepted'],datasets={}))
                else:
                    if model is None:model=load();model.config.use_cache=False
                    attention=[l.self_attn for l in model.model.layers];original=protected_digest(model)
                    def save_layer(i,diagnostics,detail,chosen):
                        np.savez_compressed(store/('initial_allocation.npz' if i==-1 else f'layer_{i}.npz'),indices=np.asarray(chosen,dtype=np.int32),
                            **{k:v.numpy() if isinstance(v,torch.Tensor) else v for k,v in diagnostics.items()})
                        write(dest/('initial_allocation.json' if i==-1 else f'layer_{i}.json'),detail)
                    result=compress(model,guide,factors,statistics,teacher,Settings(ratio,bits=args.bits,alpha=args.alpha,eta=args.eta,solver_transfers=args.solver_transfers),emit,save_layer)
                    if any(l.self_attn is not a for l,a in zip(model.model.layers,attention)):raise AssertionError('Attention object changed')
                    if protected_digest(model)!=original:raise AssertionError('Non-MLP tensors changed')
                    del attention
                    if task=='arcc':plot_allocation(result,statistics,store/'figures')
                    row=dict(task=task,run=run_id,bits=args.bits,requested_savings=ratio,actual_savings=result['actual_savings'],
                        initial_kl=result['initial_kl'],final_kl=result['final_kl'],accepted_exchanges=len(result['repair']['accepted']),
                        soft_lower=result['allocation']['reference']['lower'],soft_upper=result['allocation']['reference']['upper'],soft_penalty=result['final_soft_penalty'],count_transfers=len(result['allocation']['transfers']),
                        quality_accepted=result['quality_accepted'],status='saving_checkpoint',datasets={})
                    state['models'][f'{task}/{ratio}']=row;persist()
                    write(dest/'compression.json',result)
                    save_checkpoint(checkpoint,dict(state_dict=cpu_state_dict(model),
                        model=state['model'],model_config=model.config.to_dict(),algorithm=algorithm(args.bits),bits=args.bits,
                        group_size=64,source_fingerprints=fingerprints,nonpersistent_buffers=nonpersistent_buffers(model)))
                    # Reload the actual packed checkpoint before any official evaluation.
                    probe=guide.records[guide.fit_count][0].to('cuda')
                    with torch.no_grad():expected=model.model(input_ids=probe,use_cache=False).last_hidden_state.cpu()
                    del model;torch.cuda.empty_cache()
                    model=restore_checkpoint(checkpoint,'cuda');model.config.use_cache=False
                    with torch.no_grad():observed=model.model(input_ids=probe,use_cache=False).last_hidden_state.cpu()
                    torch.testing.assert_close(observed,expected,rtol=0,atol=0)
                    if protected_digest(model)!=original:raise AssertionError('Reload changed non-MLP tensors')
                    row['checkpoint_reload_verified']=True
                    emit(event='packed_checkpoint_reload_verified',task=task,saving=ratio)
                if protected_digest(model)!=original_digest:raise AssertionError('Reload changed original non-MLP tensors')
                if sections(model)['total_bytes']!=result['after']['total_bytes']:raise AssertionError('Reload changed registered storage')
                reloaded_kl=choice_kl(model,guide,teacher)
                if abs(reloaded_kl-result['final_kl'])>1e-7:raise AssertionError('Reload changed recorded full-student KL')
                row.update(checkpoint_reload_verified=True,reload_verification='native_runtime_buffers_v1',reloaded_kl=reloaded_kl)
                emit(event='checkpoint_integrity_verified',task=task,saving=ratio,kl=reloaded_kl)
                row['checkpoint_bytes']=checkpoint.stat().st_size
                row['serialized_savings']=1-row['checkpoint_bytes']/result['before']['total_bytes']
                row['serialized_budget_met']=ratio<=row['serialized_savings']<=ratio+.005
                if not row['serialized_budget_met']:raise ValueError('Serialized checkpoint misses storage target')
                row['status']='evaluating';state['status']='evaluating';persist()
                for evaluation_task in [task,*[t for t in TASKS if t!=task]]:
                    if evaluation_task in row['datasets']:continue
                    emit(event='evaluate_task',calibration_task=task,saving=ratio,evaluation_task=evaluation_task)
                    batch=args.batch
                    while True:
                        loader=Loader(evaluation_task,tokenizer,batch=batch);loader.collect_resources=True
                        try:
                            with torch.no_grad():score,_=evaluate(model,loader,'cuda')
                            break
                        except torch.cuda.OutOfMemoryError:
                            if batch==1:raise
                            batch=max(1,batch//2);torch.cuda.empty_cache()
                    row['datasets'][evaluation_task]=score
                    write(dest/evaluation_task/'metrics.json',score)
                    with (dest/evaluation_task/'predictions.jsonl').open('w') as f:
                        for prediction in loader.last_predictions:f.write(json.dumps(prediction)+'\n')
                    persist()
                row['status']='complete';write(dest/'metrics.json',row);persist()
                del model;model=None;torch.cuda.empty_cache()
            del statistics,teacher,guide
        state['status']='complete';persist()
    except Exception as exc:
        state.update(status='failed',error=repr(exc));persist();raise

if __name__=='__main__':main()

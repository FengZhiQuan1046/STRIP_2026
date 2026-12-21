"""GISP_2bit reasoning baseline: original GISP selection, INT2 replacement."""
import argparse,hashlib,json,os,time
from datetime import datetime
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
from methods.gisp_2bit.runtime import Trajectory,projections,SOURCE
from methods.stripv14.gisp_data import build_records,NATIVE,save_artifact
from methods.stripv14.evaluation import Loader,evaluate
from methods.stripv11.stripv11_layers import tensor_bytes

ROOT=Path(__file__).resolve().parent
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,default=str)+'\n');tmp.replace(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default='GISP_2bit_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    p.add_argument('--tokens',type=int,default=512000);p.add_argument('--iterations',type=int,default=112)
    p.add_argument('--ratio',type=float,default=.7);p.add_argument('--eval-batch',type=int,default=4)
    args=p.parse_args();os.chdir(ROOT);set_seed(0);torch.set_num_threads(4)
    log=Path('logs/baselines/GISP_2bit/Qwen3-4B')/args.run
    log.mkdir(parents=True,exist_ok=False)
    out=Path('outputs/baselines/GISP_2bit/Qwen3-4B')/args.run
    artifact=Path('npz_artifacts/GISP_2bit/Qwen3-4B')/args.run
    artifact.mkdir(parents=True)
    report=Path('docs/reports')/(args.run+'.md')
    state=dict(name='GISP_2bit',model='Qwen/Qwen3-4B',run=args.run,status='preparing',results={},config=vars(args),
      protocol='GISP native 7-task CMQA, 512000 tokens, first-order global scoring, linear 112-step schedule, skip first 10% and last decoder layer, no rollback',
      adaptations=['Qwen3 native forward preserves q/k norms and explicit head_dim; upstream Qwen2 forward is incompatible',
       'Selected structures use group-64 four-level packed INT2 instead of zeroing/deletion',
       'GQA shared K/V remain BF16, matching upstream parameter masking scope (Q/O only)',
       'Single-sequence gradient microbatches with exact token weights preserve upstream length-dependent batch loss; BF16 reduction order differs',
       'BoolQ dataset alias and Winogrande string/int label normalization use audited existing adapter'],
      source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),SOURCE,Path('methods/gisp_2bit/runtime.py'),Path('core/lowbit.py')]})
    def persist():
        write(log/'status.json',state)
        lines=['# GISP_2bit reasoning baseline','',f"Status: {state['status']}",'',
          'Backbone: Qwen/Qwen3-4B. Original GISP selection with INT2 replacement. Thresholds refer to selected decoder parameter fraction, not whole-model byte savings.','',
          '| Target selected fraction | Actual selected fraction | Whole-model byte saving | Task | Accuracy | Accuracy normalized |',
          '| --- | --- | --- | --- | --- | --- |']
        for target,row in state['results'].items():
            for task,score in row['datasets'].items():
                lines.append(f"| {target} | {row['selected_fraction']:.6f} | {row['byte_saving']:.6f} | {task} | {score.get('acc','')} | {score.get('acc_norm','')} |")
        if not state['results']:lines.append('| Pending | | | | | |')
        lines+=['','## Protocol','',state['protocol'],'','## Adaptations','']+['- '+s for s in state['adaptations']]
        report.parent.mkdir(parents=True,exist_ok=True);report.write_text('\n'.join(lines)+'\n')
    def emit(**event):
        event['time']=time.strftime('%Y-%m-%d %H:%M:%S');print(json.dumps(event),flush=True)
        with (log/'progress.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
    persist()
    try:
        tokenizer=AutoTokenizer.from_pretrained(state['model'],cache_dir='/workspace/P78123011/cache',local_files_only=True)
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        records=[];manifest={}
        for task in NATIVE:
            emit(event='prepare_calibration',task=task)
            data,validation,groups,info=build_records(task,tokenizer,args.tokens//7,0)
            info['artifact']=save_artifact(artifact,task,data,groups,validation)
            manifest[task]=info;records.extend(data)
        write(log/'data_manifest.json',manifest)
        model=AutoModelForCausalLM.from_pretrained(state['model'],cache_dir='/workspace/P78123011/cache',local_files_only=True,
                torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
        model.config.use_cache=False;initial_bytes=tensor_bytes(model)
        trajectory=Trajectory(model,records,emit);thresholds=[.2,.3,.4,.5];next_target=0
        state['status']='calibrating';persist()
        for step,ratio in enumerate(torch.linspace(0,args.ratio,args.iterations)):
            state.update(step=step,structural_ratio=float(ratio));persist();emit(event='iteration_start',step=step,ratio=float(ratio))
            scores=trajectory.scores();trajectory.select(scores,ratio);trajectory.apply()
            fraction=trajectory.selected_fraction()
            torch.save(dict(step=step,masks=trajectory.masks,scores=scores,selected_fraction=fraction),artifact/'trajectory_latest.pt')
            emit(event='iteration_complete',step=step,selected_fraction=fraction)
            if next_target<len(thresholds) and fraction>=thresholds[next_target]:
                target=thresholds[next_target];state['status']=f'evaluating_{target}';persist()
                torch.save(dict(step=step,masks=trajectory.masks,selected_fraction=fraction),artifact/f'mask_{target}.pt')
                dense={(i,b,n):m for i,b,n,m in projections(model)}
                trajectory.apply(packed=True)
                current=dict(selected_fraction=fraction,model_tensor_bytes=tensor_bytes(model),
                    byte_saving=1-tensor_bytes(model)/initial_bytes,datasets={})
                state['results'][str(target)]=current
                try:
                    for task in [*NATIVE,'siqa']:
                        emit(event='evaluate_task',target=target,task=task)
                        loader=Loader(task,tokenizer,batch=args.eval_batch);loader.collect_resources=False
                        with torch.no_grad():score,_=evaluate(model,loader,'cuda')
                        current['datasets'][task]=score
                        dest=out/f'selected_{target}'/task;write(dest/'metrics.json',score)
                        with (dest/'predictions.jsonl').open('w') as f:
                            for row in loader.last_predictions:f.write(json.dumps(row)+'\n')
                        persist();emit(event='task_complete',target=target,task=task,score=score)
                finally:
                    for (i,b,n),module in dense.items():setattr(getattr(model.model.layers[i],b),n,module)
                    del dense;torch.cuda.empty_cache()
                next_target+=1
                if next_target==len(thresholds):break
                state['status']='calibrating';persist()
        if next_target!=len(thresholds):raise RuntimeError('GISP schedule did not reach all requested evaluation thresholds')
        state['status']='complete';persist();emit(event='complete')
    except Exception as exc:
        state.update(status='failed',error=repr(exc));persist();raise

if __name__=='__main__':main()

"""Dedicated GPU0 Qwen3-4B: fresh BF16/INT8/INT4 baselines and V14 .2/.3 on OBQA."""
import argparse,csv,json,os,sys,time,shlex,subprocess,hashlib,shutil
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
MODEL='Qwen/Qwen3-4B';NAME='Qwen3-4B';MODES=['baselinebf16','baseline8bit','baseline4bit']


def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name('.'+p.name+'.tmp')
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n');tmp.replace(p)


def baseline(run,mode):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from methods.stripv14.evaluation import CACHE, Loader, evaluate
    from methods.stripv14.profiling import profile
    from methods.stripv11.stripv11_layers import PackedW4Linear, tensor_bytes
    from mlp_baselines import W8Linear
    torch.set_num_threads(4)
    class Fast4(PackedW4Linear):
        def forward(self,x):
            from accel.v14_w4a16 import linear
            return linear(x,self.packed,self.scales,self.in_features,self.group_size,4)
    class Fast8(W8Linear):
        def forward(self,x):
            from accel.v14_w4a16 import linear
            return linear(x,self.codes,self.scales,self.in_features,64,8)
    opts=dict(cache_dir=str(CACHE),local_files_only=True)
    tok=AutoTokenizer.from_pretrained(MODEL,**opts);tok.pad_token=tok.eos_token if tok.pad_token_id is None else tok.pad_token;tok.padding_side='left'
    model=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16,attn_implementation='sdpa',**opts).cuda().eval().requires_grad_(False)
    original=tensor_bytes(model)
    if mode!='baselinebf16':
        for layer in model.model.layers:
            for name in ('gate_proj','up_proj','down_proj'):
                source=getattr(layer.mlp,name)
                if source.bias is not None:raise ValueError('Expected bias-free Qwen3 MLP')
                setattr(layer.mlp,name,(Fast4 if mode=='baseline4bit' else Fast8)(source.weight))
        del source
    loader=Loader('obqa',tok,batch=4)
    score,_=evaluate(model,loader,'cuda')
    dest=Path('outputs/baselines')/mode/NAME/'obqa'/run
    predictions=list(loader.last_predictions)
    result=dict(run=run,model=MODEL,method=mode,dataset='obqa',optimization_steps=0,
        quantized_modules='MLP Gate/Up/Down only; attention unchanged',original_model_tensor_bytes=original,
        model_tensor_bytes=tensor_bytes(model),actual_savings=1-tensor_bytes(model)/original,
        kernel='Dense BF16' if mode=='baselinebf16' else 'accel.v14_w4a16 dynamic M',**score)
    if mode=='baselinebf16':
        from lm_eval.models.huggingface import HFLM
        from lm_eval.evaluator import evaluate as native_evaluate
        reference=native_evaluate(HFLM(pretrained=model,tokenizer=tok,batch_size=4),{'openbookqa':loader.task},
            bootstrap_iters=0,log_samples=False)['results']['openbookqa']
        parity={k:dict(current=score[k],gisp=reference[k+',none']) for k in ('acc','acc_norm')}
        if any(abs(v['current']-v['gisp'])>1e-12 for v in parity.values()):raise AssertionError(parity)
        write(Path('logs/summaries/stripv14')/run/'gisp_full_test_parity.json',dict(samples=500,passed=True,metrics=parity))
    write(dest/'metrics.json',result);dest.mkdir(parents=True,exist_ok=True)
    with (dest/'predictions.jsonl').open('w') as f:
        for row in predictions:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps(dict(event='baseline_score_complete',**result),indent=2),flush=True)
    tokens=tok(loader.task.doc_to_text(loader.dataset[0]),return_tensors='pt',add_special_tokens=False).input_ids[0]
    result['forward_profile']=profile(model,tokens)
    write(dest/'metrics.json',result)
    write(Path('logs/baselines')/mode/NAME/'obqa'/run/'metrics.json',result)


def read(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return None


def refresh(run):
    import numpy as np
    from matplotlib.figure import Figure
    dest=Path('logs/summaries/stripv14')/run;dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for mode in MODES:
        p=Path('outputs/baselines')/mode/NAME/'obqa'/run/'metrics.json';d=read(p)
        rows.append(dict(method=mode,source=str(p),complete=bool(d),acc=100*d['acc'] if d else '',acc_norm=100*d['acc_norm'] if d else '',
            actual_savings=d['actual_savings'] if d else '',weight_GiB=d['model_tensor_bytes']/2**30 if d else '',
            latency_ms=d['evaluation_ms_per_example'] if d else '',peak_GiB=d['peak_cuda_allocated_bytes']/2**30 if d else ''))
    for ratio in (.2,.3):
        p=Path('outputs/stripv14')/NAME/('save_'+str(ratio).replace('.','p'))/'hybrid_qkvo_w4'/run/'obqa/metrics.json';d=read(p)
        b=read(p.parent.parent/'budget.json')
        rows.append(dict(method='V14 '+str(ratio),source=str(p),complete=bool(d),acc=100*d['acc'] if d else '',acc_norm=100*d['acc_norm'] if d else '',
            actual_savings=b['actual_savings'] if b else '',weight_GiB=b['after']['total_bytes']/2**30 if b else '',
            latency_ms=d['evaluation_ms_per_example'] if d else '',peak_GiB=d['peak_cuda_allocated_bytes']/2**30 if d else ''))
    with (dest/'accuracy_comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig=Figure(figsize=(12,6));axes=fig.subplots(1,2)
    for ax,metric in zip(axes,('acc','acc_norm')):
        for row in rows[:3]:
            if row[metric]!='':ax.plot([100*row['actual_savings']],[row[metric]],'s',label=row['method'])
        values=[r for r in rows[3:] if r[metric]!='']
        if values:ax.plot([100*r['actual_savings'] for r in values],[r[metric] for r in values],'o-',label='V14 hybrid')
        ax.set(xlabel='Actual whole-model weight savings (%)',ylabel='Accuracy (%)',title='OBQA | '+metric,ylim=(0,100));ax.grid(alpha=.25)
        if ax.lines:ax.legend(fontsize=8)
    fig.suptitle('Qwen3-4B | GISP zero-shot | full 500-example OBQA test');fig.tight_layout();fig.savefig(dest/'accuracy_comparison.png',dpi=160)
    fig=Figure(figsize=(15,6));axes=fig.subplots(1,3)
    for ax,key,title in zip(axes,('latency_ms','weight_GiB','peak_GiB'),('Likelihood latency (ms/example)','Model weight storage (GiB)','Peak CUDA allocation (GiB)')):
        ax.bar(range(5),[float(r[key]) if r[key]!='' else np.nan for r in rows]);ax.set_xticks(range(5),[r['method'] for r in rows],rotation=30,ha='right');ax.set_title(title)
    fig.tight_layout();fig.savefig(dest/'resources_comparison.png',dpi=160)
    count=sum(r['complete'] for r in rows)
    write(dest/'progress.json',dict(run=run,completed_scores=count,expected_scores=5,methods=rows,dataset='obqa',model=MODEL,updated_at=datetime.now(ZoneInfo('Asia/Taipei')).isoformat()))
    return count


def launch(run):
    root=Path('logs/launches/stripv14')/run;root.mkdir(parents=True,exist_ok=False)
    write(root/'manifest.json',dict(run=run,gpu=0,model=MODEL,datasets=['obqa'],baselines=MODES,v14_savings=[.2,.3],
        v14_algorithm='hybrid_output_error_teacher_kl_v3',calibration='Native GISP get_openbookqa; all four options; all returned records consumed',seed=0,max_tokens=512000//7,
        token_budget_reference='512000 / 7, matching OBQA share of GISP cmqa_no_pad reference config',
        baseline_reuse=False,official_test_samples=500,metrics=['acc','acc_norm'],resources=True,layer_dimension_plots=True))
    files=list(Path('methods/stripv14').glob('*.py'))+[Path('run_stripv14.py'),Path('accel/v14_w4a16.py'),Path(__file__).resolve()]
    for p in files:
        rel=p.relative_to(ROOT) if p.is_absolute() else p;target=root/'source_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    write(root/'source_hashes.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    commands={
        'baselines':[sys.executable,'-u',str(Path(__file__).relative_to(ROOT)),'--role','baseline_queue','--run',run],
        'v14':[sys.executable,'-u','run_stripv14.py','--model',MODEL,'--tasks','obqa','--calibration-protocol','gisp_obqa',
            '--gisp-max-tokens',str(512000//7),'--seed','0','--savings','0.2','0.3','--run',run,'--device','cuda','--batch','4'],
        'watch':[sys.executable,'-u',str(Path(__file__).relative_to(ROOT)),'--role','watch','--run',run]}
    for lane,command in commands.items():
        logfile=root/(lane+'.log');script=root/(lane+'.sh')
        prefix=' '.join(shlex.quote(k+'='+v) for k,v in dict(env,MPLCONFIGDIR='/tmp/v14-obqa-'+lane).items() if k in ('CUDA_VISIBLE_DEVICES','HF_HUB_OFFLINE','HF_DATASETS_OFFLINE','TOKENIZERS_PARALLELISM','OMP_NUM_THREADS','MKL_NUM_THREADS','MPLCONFIGDIR'))
        script.write_text('#!/usr/bin/env bash\nset -euo pipefail\ncd '+shlex.quote(str(ROOT))+'\nexec env '+prefix+' '+shlex.join(command)+' >'+shlex.quote(str(logfile))+' 2>&1\n')
        subprocess.run(['tmux','new-session','-d','-s','stripv14_obqa_'+lane+'_gpu0','-c',str(ROOT),'bash '+shlex.quote(str(script))],check=True)
    Path('logs/launches/stripv14/latest_obqa_gisp_run.txt').write_text(run+'\n')
    print(json.dumps(dict(run=run,sessions=list(commands),summary=str(Path('logs/summaries/stripv14')/run)),indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('--run');p.add_argument('--role',choices=['launch','baseline','baseline_queue','watch'],default='launch');p.add_argument('--baseline-mode',choices=MODES)
    args=p.parse_args();run=args.run or 'v14_obqa_gisp_exact_qwen3_4b_'+datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S')
    if args.role=='launch':launch(run)
    elif args.role=='baseline':baseline(run,args.baseline_mode)
    elif args.role=='baseline_queue':
        for mode in MODES:
            logfile=Path('logs/baselines')/mode/NAME/'obqa'/run/'experiment.log';logfile.parent.mkdir(parents=True,exist_ok=True)
            with logfile.open('w') as f:
                code=subprocess.call([sys.executable,'-u',str(Path(__file__).relative_to(ROOT)),'--role','baseline','--baseline-mode',mode,'--run',run],stdout=f,stderr=subprocess.STDOUT)
            if code:raise RuntimeError(f'{mode} failed; see {logfile}')
    else:
        previous=None
        while True:
            paths=list((Path('outputs/stripv14')/NAME).glob('save_*/hybrid_qkvo_w4/'+run+'/obqa/metrics.json'))
            paths+=list(Path('outputs/baselines').glob('*/'+NAME+'/obqa/'+run+'/metrics.json'))
            signature=tuple((str(p),p.stat().st_mtime_ns) for p in sorted(paths))
            if signature!=previous:
                count=refresh(run);previous=signature
                print(json.dumps(dict(completed_scores=count,expected=5),indent=2),flush=True)
                if count==5:return
            time.sleep(30)

if __name__=='__main__':main()

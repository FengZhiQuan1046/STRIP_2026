"""Read-only live V14 overview/resource plots; no model or dataset evaluation."""
import argparse,csv,json,time,sys,subprocess
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from matplotlib.figure import Figure
ROOT=Path(__file__).resolve().parents[1]
MODELS=['Qwen3-4B','Qwen3-8B','Qwen3-14B'];TASKS='arcc arce boolq hellaswag obqa piqa siqa winogrande'.split()


def read(path):
    try:return json.loads(path.read_text())
    except (ValueError,OSError):return None


def table(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r)) or ['model','dataset','method']
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def update(run,compression='structural',scores_only=False):
    dest=ROOT/'logs/summaries/stripv14'/run;dest.mkdir(parents=True,exist_ok=True)
    allrows=[];groups=[];complete=0
    for model in MODELS:
        root=ROOT/'logs/summaries/stripv14'/model/compression/run
        history=read(root/'historical_baselines.json') or dict(baselines=[])
        results=[]
        for path in sorted(root.glob('save_*/metrics.json')):
            d=read(path)
            if d:results.append(d)
        results.sort(key=lambda d:d['budget']['requested_savings'])
        original=results[0]['budget']['before']['total_bytes'] if results else history.get('original_model_tensor_bytes')
        local=[];deltas=[]
        for baseline in history['baselines']:
            if not baseline.get('available'):continue
            size=baseline.get('model_tensor_bytes')
            local.append(dict(model=model,dataset=baseline['dataset'],method=baseline['method'],kind='historical',
                target_savings='',actual_savings=1-size/original if size and original else '',
                accuracy_pct=100*baseline['accuracy'] if baseline.get('accuracy_comparable') else '',
                likelihood_ms=baseline.get('evaluation_ms_per_example') if baseline.get('accuracy_comparable') else '',
                model_memory_GiB=size/2**30 if size else '',
                peak_memory_GiB=baseline['peak_cuda_allocated_bytes']/2**30 if baseline.get('accuracy_comparable') and baseline.get('peak_cuda_allocated_bytes') else '',
                source=baseline['source'],accuracy_comparable=baseline.get('accuracy_comparable',False),
                measurement_conditions='Historical observation; compilation/concurrency/allocator differ'))
        for result in results:
            b=result['budget'];method='V14 save '+format(b['requested_savings'],'.0%')
            if result.get('evaluation_complete'):complete+=1
            for task in TASKS:
                score=result.get('datasets',{}).get(task)
                if score is None:continue
                row=dict(model=model,dataset=task,method=method,kind='v14',target_savings=b['requested_savings'],
                    actual_savings=b['actual_savings'],accuracy_pct=100*score['accuracy'],
                    likelihood_ms=score['evaluation_ms_per_example'],model_memory_GiB=b['after']['total_bytes']/2**30,
                    peak_memory_GiB=score['peak_cuda_allocated_bytes']/2**30 if score.get('peak_cuda_allocated_bytes') else '',
                    source=str(root/('save_'+str(b['requested_savings']).replace('.','p'))/'metrics.json'),
                    accuracy_comparable=True,measurement_conditions='Resource measurements disabled' if scores_only else 'V14 concurrent lanes; full likelihood-loop timing')
                local.append(row)
                for old in history['baselines']:
                    if old.get('dataset')!=task or not old.get('available'):continue
                    match=(old.get('accuracy_comparable') and old.get('request_sha256')==score.get('request_sha256')
                        and old.get('samples')==score.get('samples') and old.get('evaluation_batch_size')==score.get('evaluation_batch_size'))
                    pair=dict(model=model,dataset=task,target=b['requested_savings'],baseline=old['method'],
                        request_and_batch_match=bool(match),timing_conditions_match=False,peak_memory_conditions_match=False,
                        baseline_source=old['source'])
                    for field,label,new in [('model_tensor_bytes','model_bytes',b['after']['total_bytes']),
                        ('evaluation_ms_per_example','likelihood_ms',score['evaluation_ms_per_example']),
                        ('peak_cuda_allocated_bytes','peak_cuda_bytes',score.get('peak_cuda_allocated_bytes'))]:
                        value=old.get(field);valid=value is not None and new is not None and (field=='model_tensor_bytes' or match)
                        pair['v14_'+label]=new;pair['historical_'+label]=value
                        pair[label+'_observed_delta']=new-value if valid else ''
                        pair[label+'_observed_delta_pct']=100*(new/value-1) if valid and value else ''
                    pair['note']='Raw observations only; historical compiled adapters, live references and GPU contention differ'
                    deltas.append(pair)
        root.mkdir(parents=True,exist_ok=True)
        table(root/'resources_vs_historical.csv',deltas)
        for metric,name,label in [('peak_memory_GiB','peak_memory_comparison','Peak allocated GPU memory (GiB)'),
                                  ('likelihood_ms','latency_bar_comparison','Likelihood latency (ms/example)')]:
            if scores_only:continue
            fig=Figure(figsize=(18,10));axes=fig.subplots(2,4).flatten()
            methods=['baselinebf16','baseline8bit','baseline4bit','ratio_0.5']+['V14 save '+format(v,'.0%') for v in [.2,.3,.4,.5]]
            for ax,task in zip(axes,TASKS):
                lookup={r['method']:r for r in local if r['dataset']==task}
                vals=[lookup[m][metric] if m in lookup and lookup[m][metric] not in ('',None) else np.nan for m in methods]
                ax.bar(range(len(methods)),vals,color=['#333333','#888888','#bbbbbb','#984ea3']+['#377eb8']*4)
                ax.set_xticks(range(len(methods)),['BF16','INT8','INT4','V13 MLP50','20%','30%','40%','50%'],rotation=60,fontsize=8)
                ax.set_title(task.upper());ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
            fig.suptitle(model+' | Historical observations and V14 | differing runtime conditions')
            fig.tight_layout(rect=(0,0,1,.95));fig.savefig(root/(name+'.png'),dpi=160)
        allrows.extend(local)
        for method in ['baselinebf16','baseline8bit','baseline4bit','ratio_0.5']+['V14 save '+format(v,'.0%') for v in [.2,.3,.4,.5]]:
            groups.append((model,method))
    table(dest/'comparison.csv',allrows)
    for field,name,title in [('accuracy_pct','accuracy_comparison','Accuracy (%)'),
            ('likelihood_ms','latency_comparison','Likelihood ms/example'),
            ('model_memory_GiB','model_memory_comparison','Model tensor storage (GiB)'),
            ('peak_memory_GiB','peak_memory_comparison','Peak allocated CUDA memory (GiB)')]:
        if scores_only and field!='accuracy_pct':continue
        values=np.full((len(groups),len(TASKS)),np.nan)
        for i,(model,method) in enumerate(groups):
            for j,task in enumerate(TASKS):
                row=next((r for r in allrows if r['model']==model and r['method']==method and r['dataset']==task),None)
                if row and row[field] not in ('',None):values[i,j]=row[field]
        maximum=100 if field=='accuracy_pct' else max(1.,float(np.nanmax(values)) if np.isfinite(values).any() else 1.)
        fig=Figure(figsize=(15,12));ax=fig.subplots();ax.imshow(values,aspect='auto',vmin=0,vmax=maximum,cmap='Blues')
        ax.set_xticks(range(len(TASKS)),[t.upper() for t in TASKS])
        ax.set_yticks(range(len(groups)),[m+' / '+s for m,s in groups],fontsize=8)
        for (i,j),value in np.ndenumerate(values):
            ax.text(j,i,'—' if np.isnan(value) else f'{value:.2f}',ha='center',va='center',fontsize=8,
                color='white' if value>.6*maximum else 'black')
        ax.set_title('STRIPv14 | '+title+'\n'+('Reasoning scores only; — = missing/pending' if scores_only else 'Historical timings differ; incompatible historical scores omitted; — = missing/pending'))
        fig.tight_layout();fig.savefig(dest/(name+'.png'),dpi=160)
    status=dict(run=run,updated_at=datetime.now(timezone.utc).isoformat(),completed_targets=complete,expected_targets=12,
        source_only='reads prior baselines and new V14 outputs; no inference executed')
    (dest/'progress.json').write_text(json.dumps(status,indent=2)+'\n')
    return complete


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--compression',choices=['structural','mixed_w4a16','hybrid_qkvo_w4'],default='hybrid_qkvo_w4');p.add_argument('--scores-only',action='store_true');p.add_argument('--interval',type=int,default=30);p.add_argument('--once',action='store_true')
    args=p.parse_args();last=None
    while True:
        files=[]
        for model in MODELS:
            root=ROOT/'logs/summaries/stripv14'/model/args.compression/args.run
            files+=list(root.glob('save_*/metrics.json'))+list(root.glob('historical_baselines.json'))
        signature=tuple((str(f),f.stat().st_mtime_ns,f.stat().st_size) for f in sorted(files) if f.exists())
        if signature!=last:
            complete=update(args.run,args.compression,args.scores_only);last=signature
            print(json.dumps(dict(event='plot_update',completed_targets=complete),indent=2),flush=True)
            if complete==12:return
        if args.once:return
        active=subprocess.run(['tmux','list-sessions','-F','#{session_name}'],capture_output=True,text=True).stdout.splitlines()
        if not any(s.startswith('stripv14_qwen3_') for s in active):return
        time.sleep(args.interval)

if __name__=='__main__':main()

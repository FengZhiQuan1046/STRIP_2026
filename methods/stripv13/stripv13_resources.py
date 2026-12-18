"""Matched V13-vs-pure-quantization resource comparisons, updated during the run."""
import csv,json
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
TASKS='arcc arce boolq hellaswag obqa piqa siqa winogrande'.split()
BASELINES=['baselinebf16','baseline8bit','baseline4bit']
METHODS=BASELINES+[f'ratio_{r:g}' for r in [.1,.3,.5,.7,.9]]+['activation','semantic','sensitivity']


def table(path,rows,fields):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def plot(run):
    data={}
    for path in Path('outputs/stripv13').glob('*/*/*/'+run+'/metrics.json'):
        d=json.loads(path.read_text())
        if d.get('version')!='v13' or d.get('run')!=run or d.get('samples',0)<1:continue
        model,task,method=path.parts[2:5]
        if not d.get('evaluation_protocol'):continue
        data[(model,task,method)]=d
    # Pure quantization weights are dataset independent. Reuse an exact byte count
    # from the same model/mode/run when an early result predates this metadata field.
    known={(m,method):d['model_tensor_bytes'] for (m,t,method),d in data.items()
           if method in BASELINES and 'model_tensor_bytes' in d}
    root=Path('logs/summaries/stripv13/resources_by_dataset_run')/run;root.mkdir(parents=True,exist_ok=True)
    comparisons=[];resources=[]
    for (model,task,method),d in sorted(data.items()):
        size=d.get('model_tensor_bytes',known.get((model,method)))
        resources.append(dict(model=model,dataset=task,method=method,samples=d['samples'],
            accuracy=d['accuracy'],batch_size=d['evaluation_batch_size'],
            latency_ms_per_example=d['evaluation_ms_per_example'],
            model_memory_GiB=size/2**30 if size is not None else '',
            peak_cuda_allocated_GiB=d['peak_cuda_allocated_bytes']/2**30,
            peak_cuda_reserved_GiB=d['peak_cuda_reserved_bytes']/2**30,
            timing_conditions='concurrent GPU; compilation included',source=str(Path('outputs/stripv13')/model/task/method/run/'metrics.json')))
        if method in BASELINES:continue
        for baseline in BASELINES:
            b=data.get((model,task,baseline))
            if not b:continue
            matched=(b.get('request_sha256')==d.get('request_sha256') and
                     b.get('evaluation_batch_size')==d.get('evaluation_batch_size') and b['samples']==d['samples'])
            bsize=b.get('model_tensor_bytes',known.get((model,baseline)))
            row=dict(model=model,dataset=task,method=method,baseline=baseline,matched_protocol=matched,
                accuracy_delta_pp=100*(d['accuracy']-b['accuracy']))
            for field,label in [('evaluation_ms_per_example','latency_ms_per_example'),
                                ('peak_cuda_allocated_bytes','peak_cuda_allocated_bytes')]:
                row[label]=d[field];row['baseline_'+label]=b[field]
                row[label+'_delta']=d[field]-b[field] if matched else ''
                row[label+'_delta_pct']=100*(d[field]/b[field]-1) if matched else ''
            row.update(model_tensor_bytes=size if size is not None else '',baseline_model_tensor_bytes=bsize if bsize is not None else '',
                model_memory_delta_bytes=size-bsize if matched and size is not None and bsize is not None else '',
                model_memory_delta_pct=100*(size/bsize-1) if matched and size is not None and bsize else '')
            comparisons.append(row)
    fields=['model','dataset','method','samples','accuracy','batch_size','latency_ms_per_example','model_memory_GiB',
        'peak_cuda_allocated_GiB','peak_cuda_reserved_GiB','timing_conditions','source']
    table(root/'resources_by_dataset_run.csv',resources,fields)
    if comparisons:table(root/'vs_pure_quantization.csv',comparisons,list(comparisons[0]))
    else:table(root/'vs_pure_quantization.csv',[],['model','dataset','method','baseline','matched_protocol'])
    for model in sorted({r['model'] for r in resources}):
        dest=root/model;dest.mkdir(exist_ok=True)
        rows=[r for r in resources if r['model']==model]
        table(dest/'resources_by_dataset_run.csv',rows,fields)
        for field,name,ylabel in [('latency_ms_per_example','latency_comparison','Latency (ms / example)'),
                                  ('model_memory_GiB','model_memory_comparison','Model tensor memory (GiB)'),
                                  ('peak_cuda_allocated_GiB','memory_comparison','Peak CUDA allocated (GiB)')]:
            fig=Figure(figsize=(18,9));axes=fig.subplots(2,4).flatten()
            for ax,task in zip(axes,TASKS):
                current={r['method']:r for r in rows if r['dataset']==task}
                vals=[current[m][field] if m in current and current[m][field]!='' else np.nan for m in METHODS]
                colors=['#888888','#555555','#222222']+['#377eb8']*5+['#ff7f00','#4daf4a','#984ea3']
                ax.bar(range(len(METHODS)),vals,color=colors)
                ax.set_xticks(range(len(METHODS)),[m.replace('baseline','base').replace('ratio_','r=') for m in METHODS],rotation=75,fontsize=7)
                ax.set_title(task.upper());ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.2)
            fig.suptitle('STRIPv13 | '+model+' | '+name.replace('_',' ')+'\nConcurrent GPU measurements; blank = pending')
            fig.tight_layout(rect=(0,0,1,.94));fig.savefig(dest/(name+'.png'),dpi=160)

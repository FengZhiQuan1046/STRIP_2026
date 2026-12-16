"""Collect measured resources, preserving absent measurements as empty CSV cells."""
from pathlib import Path
import json,csv,collections
from matplotlib.figure import Figure

DEST=Path('logs/summaries/resource_comparison')
def main():
    DEST.mkdir(parents=True,exist_ok=True)
    rows=[]
    paths=[]
    for group in ('baselines','stripv11','stripv12'):
        for p in Path('outputs',group).rglob('*metrics.json'):
            if p.is_symlink() or any(x.is_symlink() for x in p.parents):continue
            d=json.loads(p.read_text())
            if group=='baselines':
                model,task,mode=d['model'].split('/')[-1],d['task'],d['mode']
                run=d.get('run','baseline')
                score=d
            elif group=='stripv12':
                model,task,mode=d['model'].split('/')[-1],d['task'],d['mode']
                run=p.parent.name
                score=d
            else:
                config=p.parent/'run_config.json'
                if not config.exists():continue
                conf=json.loads(config.read_text())
                model,task,mode=conf['model_name_or_path'].split('/')[-1],conf['task_name'],conf['mode']
                run=p.parent.name
                score=d.get('selected',{})
            storage=score.get('model_tensor_bytes')
            if storage is None:continue
            record=dict(model=model,method=mode,run=run,dataset=task,weight_storage_bytes=storage,
                        weight_storage_gib=storage/2**30,accuracy=score.get('accuracy'),
                        evaluation_ms_per_example=score.get('evaluation_ms_per_example'),
                        peak_cuda_allocated_bytes=score.get('peak_cuda_allocated_bytes'),
                        peak_cuda_reserved_bytes=score.get('peak_cuda_reserved_bytes'),
                        measurement_status='measured' if score.get('evaluation_ms_per_example') is not None else 'latency_and_peak_memory_not_recorded',
                        source=str(p))
            rows.append(record)
    rows.sort(key=lambda r:(r['model'],r['method'],r['run'],r['dataset']))
    with (DEST/'resources_by_dataset_run.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    groups=collections.defaultdict(list)
    baseline={}
    for r in rows:
        groups[r['model'],r['method'],r['run']].append(r)
        if r['method']=='baselinebf16':baseline[r['model']]=r['weight_storage_gib']
    summary=[]
    for (model,mode,run),rs in groups.items():
        sizes=[r['weight_storage_gib'] for r in rs]
        summary.append(dict(model=model,method=mode,run=run,completed_datasets=len(rs),
                            min_weight_gib=min(sizes),max_weight_gib=max(sizes),
                            weight_reduction_vs_dense_bf16_pct=100*(1-sum(sizes)/len(sizes)/baseline[model]) if model in baseline else None,
                            latency_ms_per_example=None,peak_inference_memory_gib=None))
    with (DEST/'resources_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    for model in sorted(baseline):
        rs=[r for r in summary if r['model']==model]
        fig=Figure(figsize=(13,max(5,len(rs)*.35)))
        ax=fig.subplots()
        labels=[r['method']+' / '+r['run'] for r in rs]
        ax.barh(range(len(rs)),[r['max_weight_gib'] for r in rs],color='#24679a')
        ax.set_yticks(range(len(rs)),labels,fontsize=7)
        ax.set(xlabel='Registered model weight and buffer storage (GiB)',
               title=model+' | Persistent storage by method and run')
        ax.grid(axis='x',alpha=.2)
        ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(DEST/(model+'_weight_storage.png'),dpi=150)
    print('dataset rows',len(rows),'summary rows',len(summary))
    for r in summary:
        if r['model']=='Qwen3-4B':
            print(r['method'],r['run'],round(r['min_weight_gib'],3),round(r['max_weight_gib'],3))
if __name__=='__main__':main()

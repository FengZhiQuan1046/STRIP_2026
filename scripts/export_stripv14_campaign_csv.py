"""Export existing V14 campaign metrics and readable layer data without inference."""
import argparse,csv,json
from pathlib import Path

MODELS=['Qwen3-4B','Qwen3-8B','Qwen3-14B']
TASKS='arcc arce boolq hellaswag obqa piqa siqa winogrande'.split()


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def flatten(value,prefix=''):
    row={}
    for key,item in value.items():
        name=prefix+key
        if isinstance(item,dict):row.update(flatten(item,name+'.'))
        elif not isinstance(item,list):row[name]=item
    return row


def export(run):
    dest=Path('logs/summaries/stripv14')/run
    if not dest.exists():raise FileNotFoundError(dest)
    tables={name:[] for name in ['accuracy','dataset_metrics','budgets','layer_dimensions','layer_diagnostics','precision_allocation','forward_latency','heldout_quality','teacher_training_metrics','run_settings']}
    for model in MODELS:
        for savings in [.2,.3,.4,.5]:
            group='0203' if savings<.4 else '0405';source_run=run+'_'+group;tag='save_'+str(savings).replace('.','p')
            base=Path('outputs/stripv14')/model/tag/'hybrid_qkvo_w4'/source_run
            summary=dest.parent/model/'hybrid_qkvo_w4'/source_run
            metrics_path=summary/tag/'metrics.json';metrics=read(metrics_path) or read(base/'metrics.json')
            budget=metrics.get('budget') or read(base/'budget.json')
            datasets=dict(metrics.get('datasets',{}))
            for task in TASKS:
                score=read(base/task/'metrics.json')
                if score:
                    if task in datasets and score!=datasets[task]:raise ValueError(f'Conflicting scores: {base}/{task}')
                    datasets[task]=score
            status=('evaluation_complete' if metrics.get('evaluation_complete') and len(datasets)==len(TASKS) else 'partial_evaluation' if datasets else 'compressed_not_evaluated' if budget else 'no_result')
            context=dict(model=model,target_savings=savings,actual_savings=budget.get('actual_savings',''),status=status,source_run=source_run)
            wide=dict(context,completed_datasets=len(datasets),evaluation_complete=bool(metrics.get('evaluation_complete')),quality_verified=metrics.get('quality_verified',''),quality_accepted=metrics.get('quality_accepted',''))
            for task in TASKS:
                score=datasets.get(task,{})
                wide[task+'_accuracy_pct']=100*score['accuracy'] if 'accuracy' in score else ''
                wide[task+'_primary_metric']=score.get('primary_metric','')
                wide[task+'_samples']=score.get('samples','')
                if score:
                    tables['dataset_metrics'].append(dict(context,dataset=task,accuracy_pct=100*score['accuracy'],**flatten(score),source=str(base/task/'metrics.json') if (base/task/'metrics.json').exists() else str(metrics_path)))
            tables['accuracy'].append(wide)
            if not budget:continue
            tables['budgets'].append(dict(context,**flatten({k:v for k,v in budget.items() if k!='layers'}),source=str(base/'budget.json')))
            tables['run_settings'].append(dict(context,**flatten(read(base/'run_config.json') or read(summary/'run_config.json'))))
            for layer in budget.get('layers',[]):
                tables['layer_diagnostics'].append(dict(context,**flatten(layer)))
                for allocation in layer.get('precision_allocation',[]):
                    tables['precision_allocation'].append(dict(context,layer=layer['layer'],**allocation))
            path=summary/tag/'layer_compression.csv'
            if path.exists():
                with path.open(newline='') as f:
                    tables['layer_dimensions'].extend(dict(context,**row,source=str(path)) for row in csv.DictReader(f))
            for measurement in metrics.get('forward_profile',{}).get('measurements',[]):
                tables['forward_latency'].append(dict(context,**flatten(measurement)))
            for role,result in (metrics.get('heldout_quality') or {}).items():
                shared=flatten({k:v for k,v in result.items() if k!='by_task'})
                for task,score in result.get('by_task',{}).items():
                    tables['heldout_quality'].append(dict(context,role=role,dataset=task,**shared,**flatten(score)))
        # Teacher checks belong to a lane, not to either compression target.
        for group in ['0203','0405']:
            source_run=run+'_'+group;root=dest.parent/model/'hybrid_qkvo_w4'/source_run
            for role,results in read(root/'teacher_training_metrics.json').items():
                for task,score in results.items():tables['teacher_training_metrics'].append(dict(model=model,source_run=source_run,role=role,dataset=task,**flatten(score)))
    index=[]
    for name,rows in tables.items():
        fields=list(dict.fromkeys(k for row in rows for k in row)) or ['model','target_savings','status']
        path=dest/('v14_'+name+'.csv')
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        with path.open(newline='',encoding='utf-8-sig') as f:assert len(list(csv.DictReader(f)))==len(rows)
        index.append(dict(file=path.name,rows=len(rows)))
    with (dest/'v14_csv_index.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['file','rows']);writer.writeheader();writer.writerows(index)
    print(json.dumps(dict(directory=str(dest),tables=index),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);export(p.parse_args().run)

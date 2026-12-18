"""V13-only score tables; never mix results from legacy evaluation protocols."""
import argparse,csv,json,fcntl
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
TASKS='arcc arce boolq hellaswag obqa piqa siqa winogrande'.split()
RATIOS=[.1,.3,.5,.7,.9]
MODELS=['Qwen3-4B','Qwen3-8B','Qwen3-14B','Llama-3.1-8B-Instruct','Llama-2-7b-hf','Mistral-7B-v0.3']
METHODS=['baselinebf16','baseline8bit','baseline4bit','activation','semantic','sensitivity']

def score(run,model,task,method):
    p=Path('outputs/stripv13')/model/task/method/run/'metrics.json'
    if not p.exists():return ''
    d=json.loads(p.read_text())
    if d.get('version')!='v13' or d.get('run')!=run:return ''
    if d.get('samples',0)<1:return ''
    return round(100*d['accuracy'],4)

def draw(dest,rows,title):
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'accuracy_comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig=Figure(figsize=(12,max(5,len(rows)*.38+1.5)));ax=fig.subplots()
    vals=np.array([[r[t] if r[t]!='' else np.nan for t in TASKS] for r in rows],dtype=float)
    ax.imshow(vals,aspect='auto',vmin=0,vmax=100,cmap='Blues')
    ax.set_xticks(range(len(TASKS)),[t.upper() for t in TASKS])
    ax.set_yticks(range(len(rows)),[r['model']+' / '+str(r.get('int4_fraction',r.get('method'))) for r in rows])
    for (i,j),v in np.ndenumerate(vals):
        ax.text(j,i,'—' if np.isnan(v) else f'{v:.2f}',ha='center',va='center',color='white' if v>60 else 'black',fontsize=9)
    ax.set_title(title+'\nGISP zero-shot | HellaSwag acc_norm; other tasks acc | blank = pending')
    fig.tight_layout();fig.savefig(dest/'accuracy_comparison.png',dpi=160)

def plot(run):
    root=Path('logs/summaries/stripv13');root.mkdir(parents=True,exist_ok=True)
    with (root/'.plot.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        allrows=[]
        for model in MODELS:
            rows=[dict(model=model,int4_fraction=r,**{t:score(run,model,t,f'ratio_{r:g}') for t in TASKS}) for r in RATIOS]
            allrows.extend(rows)
            draw(root/'ratio_comparison'/run/model,rows,'STRIPv13 | Global INT4 channel fractions | '+model)
            methods=[dict(model=model,method=m,**{t:score(run,model,t,m) for t in TASKS}) for m in METHODS]
            draw(root/'method_comparison'/run/model,methods,'STRIPv13 | Baselines and adaptive SVD allocation | '+model)
        draw(root/'ratio_comparison'/run,allrows,'STRIPv13 | Complete-split accuracy (%)')
        from methods.stripv13.stripv13_resources import plot as resource_plot
        resource_plot(run)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');plot(p.parse_args().run)

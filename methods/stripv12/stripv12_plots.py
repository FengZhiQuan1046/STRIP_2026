"""CPU-only figures for STRIPv12. Run from the project root."""
from methods.stripv12.stripv12_paths import task_dir, summary_dir
import csv
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
from matplotlib.figure import Figure

MODES = ['stripv12_activation','stripv12_semantic','stripv12_sensitivity']
TASKS = 'arcc arce boolq hellaswag obqa piqa siqa winogrande'.split()
BITS = [2,4,8,16]
COLORS = ['#53749D','#0F9687','#ECA343','#A64561']


def save(fig, path):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    fig.savefig(tmp,format='png',dpi=150,facecolor='white')
    tmp.replace(path)


def allocation(root, dest, model, mode, task):
    projections = ['gate_proj','up_proj','down_proj']
    counts = {}
    with (root/'allocation.csv').open() as f:
        for row in csv.DictReader(f):
            layer = int(row['layer'])
            if layer not in counts:
                counts[layer] = np.zeros((3,4),dtype=int)
            counts[layer][projections.index(row['projection']),BITS.index(int(row['bits']))] += 1
    data = np.stack([counts[i] for i in range(len(counts))])
    totals = data.sum(axis=(0,1))
    fig = Figure(figsize=(12,8))
    fig.subplots_adjust(left=.08,right=.97,top=.81,bottom=.12,hspace=.43)
    fig.text(.08,.932,'SVD component precision by layer',fontsize=20,weight='bold',color='#142C46')
    fig.text(.08,.887,f'{model}    /    {mode.split("_")[-1].title()}    /    {task.upper()}     •     {totals.sum():,} components',fontsize=12)
    for k,label in enumerate(['INT2','INT4','INT8','BF16']):
        fig.text(.08+.225*k,.838,f'■  {label}    {totals[k]/totals.sum():.2%}',color=COLORS[k],weight='bold',fontsize=11)
    for p,ax in enumerate(fig.subplots(3,1,sharex=True)):
        values = data[:,p,:]
        bottom = np.zeros(len(data))
        for k in range(4):
            y = values[:,k]/values.sum(axis=1)*100
            ax.bar(range(len(data)),y,bottom=bottom,color=COLORS[k],width=.88)
            bottom += y
        ax.set(xlim=(-.6,len(data)-.4),ylim=(0,100),yticks=[0,50,100],yticklabels=['0%','50%','100%'])
        ax.set_title(['Gate','Up','Down'][p],loc='left',weight='bold',fontsize=11)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=9)
    ax.set_xticks(range(len(data)))
    ax.set_xlabel('Layer index',labelpad=7)
    fig.text(.08,.025,'Each bar shows the share of singular components in one projection. Legend percentages cover all three projections.',fontsize=10,color='#42556A')
    save(fig,dest/(mode+'_'+task+'_precision_by_layer.png' if os.environ.get('V12_RUN') else 'precision_by_layer.png'))


def refresh(model):
    methods = ['baselinebf16','baseline8bit','baseline4bit','stripv11'] + MODES
    scores = np.full((7,len(TASKS)),np.nan)
    for i,mode in enumerate(methods):
        for j,task in enumerate(TASKS):
            run = os.environ.get('V12_RUN','oneshot_initial')
            root = (Path('outputs/baselines')/mode/model/task if i<3 else
                    task_dir('outputs',model,task,mode,run))
            metrics = root/'metrics.json'
            if mode=='stripv11':
                candidates=sorted(Path('outputs/stripv11',model,'backbone',task).glob('*/*/*global_half*/stripv11_metrics.json'))
                if candidates:
                    scores[i,j]=100*json.loads(candidates[-1].read_text())['selected']['accuracy']
                continue
            if metrics.exists():
                scores[i,j] = 100*json.loads(metrics.read_text())['accuracy']
            if i<3:
                continue
            dest = task_dir('logs',model,task,mode,run)
            if os.environ.get('V12_RUN'):
                dest=summary_dir(model,os.environ['V12_RUN'])
                dest.mkdir(parents=True,exist_ok=True)
            source = root/'allocation.csv'
            image = dest/'precision_by_layer.png'
            if source.exists() and (not image.exists() or image.stat().st_mtime<source.stat().st_mtime):
                if metrics.exists() or (model=='Qwen3-4B' and sum(1 for _ in source.open())==276481):
                    allocation(root,dest,model,mode,task)
                    print('Rendered',dest,flush=True)
    fig = Figure(figsize=(12,5.5))
    ax = fig.add_axes([.17,.16,.81,.65])
    fig.text(.035,.91,f'{model}   /   Reasoning accuracy (%)',fontsize=19,weight='bold',color='#142C46')
    ax.imshow(scores,aspect='auto',vmin=0,vmax=100,cmap='Blues')
    ax.set_facecolor('#EFF2F6')
    ax.set_xticks(range(8),[s.upper() for s in TASKS])
    ax.xaxis.tick_top()
    ax.set_yticks(range(7),['Dense BF16','Dense INT8','Dense INT4','V11 BF16+INT4','V12 Activation','V12 Semantic','V12 Sensitivity'])
    ax.tick_params(length=0,pad=8,labelsize=10)
    ax.spines[:].set_visible(False)
    for (i,j),v in np.ndenumerate(scores):
        ax.text(j,i,'—' if np.isnan(v) else f'{v:.2f}',ha='center',va='center',
                color='white' if v>=62 else '#142C46',weight='bold')
    ax.axhline(2.5,color='white',linewidth=4)
    fig.text(.035,.055,'V11 uses a larger storage budget. Darker cells indicate higher accuracy. A dash means no completed result is available.',color='#42556A')
    save(fig,(summary_dir(model,os.environ['V12_RUN'])/'accuracy_comparison.png') if os.environ.get('V12_RUN') else summary_dir(model,'oneshot_initial')/'accuracy_comparison.png')


if __name__ == '__main__':
    import sys
    model = sys.argv[1]
    pids = sys.argv[2:]
    while True:
        running = any(Path('/proc',pid).exists() for pid in pids)
        try:
            refresh(model)
        except Exception:
            traceback.print_exc()
            if not running:
                raise
        if not running:
            break
        time.sleep(30)

"""Plot CSV evaluation latency without treating missing observations as zero."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure


def plot(source, destination):
    rows=list(csv.DictReader(Path(source).open()))
    models=sorted({r['model'] for r in rows})
    fig=Figure(figsize=(14,max(4,3.5*len(models))))
    axes=fig.subplots(len(models),1,squeeze=False).ravel()
    measured=0
    for ax,model in zip(axes,models):
        valid=[]
        for r in rows:
            if r['model']!=model:
                continue
            try:
                value=float(r['evaluation_ms_per_example'])
            except (ValueError,TypeError):
                continue
            if math.isfinite(value) and value>=0:
                valid.append((r,value))
        ax.set_title(model,loc='left',weight='bold',fontsize=12)
        ax.set_ylabel('Evaluation latency (ms/example)')
        if not valid:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(.5,.5,'No measured latency values\nCSV cells are empty; no bars can be plotted.',
                    transform=ax.transAxes,ha='center',va='center',fontsize=12,color='#526273')
            ax.spines[['top','right','bottom']].set_visible(False)
            continue
        measured+=len(valid)
        labels=[r['method']+' / '+r['dataset']+'\n'+r['run'] for r,v in valid]
        bars=ax.bar(np.arange(len(valid)),[v for r,v in valid],color='#2878AF',width=.7)
        ax.set_xticks(np.arange(len(valid)),labels,rotation=65,ha='right',fontsize=7)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y',alpha=.2)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        if len(valid)<=24:
            ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
    fig.suptitle('Evaluation latency by model, method, dataset and run',fontsize=17,weight='bold')
    fig.text(.02,.015,f'{measured} measured rows / {len(rows)} total rows. Missing values are omitted. Compare matching batch sizes and hardware conditions.',
             fontsize=10,color='#526273')
    fig.tight_layout(rect=(0,.05,1,.96))
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(destination,dpi=160)
    print(destination, 'measured rows',measured)
    return measured


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--csv',default='logs/summaries/resource_comparison/resources_by_dataset_run.csv')
    parser.add_argument('--output',default='logs/summaries/resource_comparison/latency_comparison.png')
    args=parser.parse_args()
    plot(args.csv,args.output)

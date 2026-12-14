#!/usr/bin/env python3
"""Separate existing output-level group tests into module/depth bar charts."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from analyze_format_token_attention import ROOT, MODELS, finish, plt, save

DEFAULT = ROOT/'preliminary/results/20261208_211721_deu_group_sufficiency_v2'
TASKS = ['arcc','arce','boolq','obqa','piqa','siqa','winogrande','hellaswag']
LABELS = dict(zip(TASKS,['ARC-C','ARC-E','BoolQ','OBQA','PIQA','SIQA','WinoGrande','HellaSwag']))
BANDS = [(0,'shallow','Shallow'),(1,'middle','Middle'),(2,'deep','Deep')]
NOTES = [
    'X identifies datasets, not motif indices. Each tick gives the zero-based target-anchor layer L and selected group size k. Each bar is one completed motif, not a dataset-wide average.',
    'Up/Down classify the TARGET ANCHOR module. Up and Down members can coexist in the source group, and additional downstream targets can use either module.',
    'Depth bands follow the original target-layer split: shallow/middle/deep are the first/second/final third of model layers. They are displayed in separate panels and separate files.',
    'margin_s compares the answer margin after retaining only G inside the candidate pool with the clean margin. margin_n compares removing G with removing the full pool. Both are RMS-normalized by full-pool disruption; lower is better.',
    'Margin bars show saved held-out estimates with exact prompt-bootstrap 95% interval endpoints. The dotted 0.20 line is the reference tolerance, not an accuracy drop. Output support also requires sufficient reference disruption.',
    'Accuracy bars: clean = original model; remove G = group ablation; keep G in pool = remove pool members outside G. The rest of the model remains active in all conditions.',
    'Each motif uses 16 held-out examples from its task. Accuracy intervals were not stored and are not invented. Different motifs can share prompts; connected trends and independent-sample significance are not claimed.',
    'Gray N/A columns are unmeasured cases, not zero scores. Calibration-selected fallback groups can be present; inclusion in these figures does not certify sufficiency or necessity.']


def records(rows):
    result=[]
    for i,row in enumerate(rows):
        m=row['motif']; chosen=next(x for x in row['methods'] if x['method']=='graph_minimal')
        site='up_proj' if '_up_proj_' in m['key'] else 'down_proj'
        result.append(dict(original_index=i,key=m['key'],task=m['task'],module=site,
            band=int(m['band']),target_layer=int(m['target_layer']),group_size=chosen['size'],
            samples=len(row['test_case_ids']),reference_rms=row['output_reference_rms'],
            output_equivalence_supported=chosen['output_joint_equivalence_supported'],
            calibration_feasible=chosen['calibration_feasible'],
            **{k:chosen['scores']['test'][k] for k in ['margin_s','margin_n']},
            **{f'{k}_{suffix}':chosen['intervals'][k][j] for k in ['margin_s','margin_n'] for j,suffix in enumerate(['lo','hi'])},
            **chosen['output_behaviour']))
    return pd.DataFrame(result)


def subset(frame,site,band):
    return frame[frame.module.eq(site)&frame.band.eq(band)].set_index('task').reindex(TASKS)


def draw_axis(axis,data,kind):
    x=np.arange(len(TASKS))
    if kind=='margin':
        specs=[('margin_s','Sufficiency error (margin_s)','#1f77b4'),
               ('margin_n','Necessity coverage error (margin_n)','#ff7f0e')]
        width=.34
    else:
        specs=[('clean_accuracy','Clean model','#1f77b4'),
               ('ablate_group_accuracy','Remove G','#ff7f0e'),
               ('restore_group_accuracy','Keep G inside pool','#2ca02c')]
        width=.24
    for j,(key,label,color) in enumerate(specs):
        xx=x+(j-(len(specs)-1)/2)*width
        axis.bar(xx,data[key],width=width,color=color,label=label)
        if kind=='margin':
            lo=data[key+'_lo'].to_numpy(); hi=data[key+'_hi'].to_numpy()
            supported=np.isfinite(lo)&np.isfinite(hi)
            axis.vlines(xx[supported],lo[supported],hi[supported],colors='black',linewidth=.9)
            axis.hlines(lo[supported],xx[supported]-.035,xx[supported]+.035,colors='black',linewidth=.9)
            axis.hlines(hi[supported],xx[supported]-.035,xx[supported]+.035,colors='black',linewidth=.9)
    labels=[]
    for i,(task,row) in enumerate(data.iterrows()):
        if pd.isna(row['target_layer']):
            labels.append(LABELS[task]+'\nN/A')
            axis.axvspan(i-.43,i+.43,color='gray',alpha=.13)
            axis.text(i,.06,'Not measured',rotation=90,ha='center',va='bottom',fontsize=7,
                      transform=axis.get_xaxis_transform(),color='dimgray')
        else:
            labels.append(f'{LABELS[task]}\nL{int(row.target_layer)}, k={int(row.group_size)}')
    axis.set_xticks(x,labels,fontsize=8)
    axis.set_xlabel('Dataset, target-anchor layer L, and selected group size k')
    axis.grid(axis='y',alpha=.2); axis.set_axisbelow(True)
    if kind=='margin':
        axis.axhline(.2,color='gray',ls=':',label='Reference tolerance: 0.20')
        upper=max(.25,float(data[['margin_s_hi','margin_n_hi','margin_s','margin_n']].max().max()))*1.15
        axis.set_ylim(0,upper)
        axis.set_ylabel('Normalized answer-margin error (lower is better)')
    else:
        axis.set_ylim(0,1.13); axis.set_ylabel('Held-out answer-option accuracy (0–1)')
    axis.legend(fontsize=8,ncols=1 if kind=='margin' else 3,loc='upper right')


def plot_model(name,rows,folder):
    folder=Path(folder); dest=folder/'output_by_module_depth'; dest.mkdir(parents=True,exist_ok=True)
    frame=records(rows)
    frame.to_csv(dest/'plot_data.csv',index=False)
    axes_map={}
    for site in ['up_proj','down_proj']:
        for bid,band,_ in BANDS:
            table=subset(frame,site,bid).reset_index()[['task','key','original_index','target_layer','group_size']]
            axes_map[f'{site}_{band}']=json.loads(table.to_json(orient='records'))
    save(dest/'plot_axes.json',axes_map)
    for site in ['up_proj','down_proj']:
        for bid,band,label in BANDS:
            fig,axes=plt.subplots(1,2,figsize=(17,5.3))
            data=subset(frame,site,bid)
            draw_axis(axes[0],data,'margin'); draw_axis(axes[1],data,'accuracy')
            axes[0].set_title('Output sufficiency and necessity errors')
            axes[1].set_title('Actual held-out answer accuracy')
            finish(fig,dest/f'{site}_{band}.png',NOTES,
                   title=f'{name} | {site.replace("_proj", "").title()} target anchors | {label} layers | separate cases')
    legacy=folder/'output_sufficiency_necessity_legacy_mixed.png'
    old=folder/'output_sufficiency_necessity.png'
    if old.exists() and not legacy.exists(): shutil.copy2(old,legacy)
    # Update the original image path to a clearly separated overview as well.
    for kind,filename in [('margin','output_sufficiency_necessity.png'),('accuracy','output_accuracy_by_module_depth.png')]:
        fig,axes=plt.subplots(3,2,figsize=(19,15))
        for row,(bid,band,label) in enumerate(BANDS):
            for col,site in enumerate(['up_proj','down_proj']):
                axis=axes[row,col]
                draw_axis(axis,subset(frame,site,bid),kind)
                axis.set_title(f'{site.replace("_proj", "").title()} target anchors | {label} layers')
        finish(fig,folder/filename,NOTES,title=f'{name} | output {"sufficiency / necessity" if kind=="margin" else "accuracy"} | Up/Down and depth separated')
    return frame


def write_index(root):
    path=root/'output_by_module_depth.md'
    lines=['# Output sufficiency and necessity: Up/Down and depth separated','',
           'These are re-plots of the existing measurements. No model inference, new selection, or training is performed. Each module/depth combination is a separate grouped-bar figure. X names the dataset, actual target-anchor layer, and group size.','',
           '| Target module | Depth band | Qwen3-4B | Qwen3-8B | Qwen3-14B |',
           '|---|---|---|---|---|']
    for site in ['up_proj','down_proj']:
        for _,band,label in BANDS:
            links=[f'[bars]({name}/output_by_module_depth/{site}_{band}.png)' for name in MODELS]
            lines.append(f'| {site} | {label} | '+' | '.join(links)+' |')
    lines+=['','## Overview figures','']
    for name in MODELS:
        lines.append(f'- {name}: [margin errors]({name}/output_sufficiency_necessity.png), [accuracy]({name}/output_accuracy_by_module_depth.png), [plot data]({name}/output_by_module_depth/plot_data.csv).')
    lines+=['','## Reading guide','',*['- '+x for x in NOTES],'',
            'Depth ranges: Qwen3-4B/8B use target layers 0–11, 12–23, 24–35; Qwen3-14B uses 0–13, 14–26, 27–39. Missing 14B measurements remain N/A. Each margin panel includes its full saved interval range; vertical scales may differ between panels, so compare values and tick labels. Original mixed-index figures are archived as `output_sufficiency_necessity_legacy_mixed.png`.']
    path.write_text('\n'.join(lines)+'\n')
    return path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT)
    parser.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    args=parser.parse_args(); all_frames=[]
    for name in args.models:
        folder=args.source/name
        rows=json.loads((folder/'summary.json').read_text())
        plot_model(name,rows,folder)
        print(name,len(rows),'measured motifs; six separated bar figures and two overview figures written',flush=True)
    for name in MODELS:
        path=args.source/name/'output_by_module_depth/plot_data.csv'
        if path.exists():
            frame=pd.read_csv(path); frame.insert(0,'model',name); all_frames.append(frame)
    pd.concat(all_frames,ignore_index=True).to_csv(args.source/'output_by_module_depth.csv',index=False)
    index=write_index(args.source)
    report=args.source/'report.md'
    text=report.read_text()
    link='[Updated: separate Up/Down and shallow/middle/deep bar charts](output_by_module_depth.md).'
    if link not in text:
        lines=text.splitlines(); lines[1:1]=['',link,'']
        report.write_text('\n'.join(lines)+'\n')
    print(index,flush=True)


if __name__=='__main__':
    main()

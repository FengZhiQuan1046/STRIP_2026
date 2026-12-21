"""Export final per-layer bars in the V15.3 style for V15.0-V15.5 records."""
import argparse,csv,json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
TASKS=('arcc','arce','boolq','hellaswag','obqa','piqa','siqa','winogrande')
LABELS=dict(zip(TASKS,('ARC-C','ARC-E','BoolQ','HellaSwag','OBQA','PIQA','SIQA','Winogrande')))
TARGETS=(.2,.3,.4,.5)

def write_csv(path,rows):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def export_case(source,dest,version,task,target,run,bits):
    result=json.loads(source.read_text());layers=sorted(result['layers'],key=lambda row:row['layer'])
    x=np.array([r['layer'] for r in layers]);final=np.array([r['lowbit_count'] if 'lowbit_count' in r else r[f'int{bits}_channels'] for r in layers]);width=np.array([r['lowbit_count']+r['bf16_count'] if 'lowbit_count' in r else r['original_channels'] for r in layers]);high=width-final
    if len(layers)!=36 or not np.array_equal(x,np.arange(36)) or not np.all(width==9728):raise ValueError('Expected all 36 Qwen3-4B layers: '+str(source))
    if bool((final<0).any()) or bool((final>width).any()):raise ValueError('Invalid recorded neuron count')
    soft_reference=result.get('allocation',{}).get('reference')
    initial=np.array([r['initial_lowbit_count'] for r in layers]) if all('initial_lowbit_count' in r for r in layers) else None
    delta=final-initial if initial is not None else None
    label=LABELS[task]+(' evaluation (shared calibration)' if version=='15.0' else '');stem=f'{task}_save_{target:g}_layerwise_lowbit_neurons'
    figure=Figure(figsize=(17,6.4),layout='constrained');ax=figure.subplots()
    bars=ax.bar(x,final,width=.74,color='#3477B8',label=f'Final {bits}-bit neuron count',zorder=3)
    if initial is not None:ax.plot(x,initial,color='#D87917',linestyle='--',marker='.',markersize=4,linewidth=1.3,label='Initial recorded count',zorder=4)
    if soft_reference is not None:
        lower=soft_reference['lower'];upper=soft_reference['upper']
        ax.axhspan(lower*width[0],upper*width[0],color='#15936d',alpha=.10,zorder=0)
        ax.axhline(lower*width[0],color='#15936d',linestyle='--',linewidth=1.1,label=f'Soft lower: {lower:.2%}')
        ax.axhline(upper*width[0],color='#15936d',linestyle='--',linewidth=1.1,label=f'Soft upper: {upper:.2%}')
    ax.axhline(int(width[0]),color='#777777',linewidth=1,linestyle=':',label='Original width: 9,728 neurons')
    for bar,value in zip(bars,final):ax.annotate(f'{value:,}',(bar.get_x()+bar.get_width()/2,value),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',rotation=90,fontsize=8)
    ax.set(ylabel=f'MLP neurons assigned to {bits}-bit',ylim=(0,int(width[0])*1.15),xlim=(-.7,35.7));ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=6));ax.grid(axis='y',alpha=.22,zorder=0);ax.legend(loc='upper right',fontsize=9,ncol=2)
    right=ax.secondary_yaxis('right',functions=(lambda count:count*100/width[0],lambda pct:pct*width[0]/100));right.set_ylabel('Fraction of layer MLP neurons (%)');right.set_yticks([0,25,50,75,100])
    ax.set_xlabel('Decoder layer index (zero-based)');ax.set_xticks(x)
    fraction=float(final.sum()/width.sum());actual=result['actual_savings']
    figure.suptitle(f'V{version} {bits}-bit MLP allocation | {label} | {target:.0%} whole-model storage saving target\nActual storage saving: {actual:.3%}; selected MLP neurons: {fraction:.2%}; counts refer to quantized neurons, not deleted neurons',fontsize=13)
    png=dest/(stem+'.png');pdf=dest/(stem+'.pdf');figure.savefig(png,dpi=180);figure.savefig(pdf);figure.clear()
    rows=[dict(dataset=task,target_saving=target,layer=int(i),original_neurons=int(w),initial_lowbit_neurons=int(initial[n]) if initial is not None else '',lowbit_neurons=int(b),bf16_neurons=int(h),lowbit_fraction=float(b/w),final_minus_initial=int(delta[n]) if delta is not None else '',compression_complete=True) for n,(i,w,b,h) in enumerate(zip(x,width,final,high))]
    if soft_reference is not None:
        for row in rows:row.update(soft_lower_fraction=lower,soft_upper_fraction=upper,below_soft_lower=max(0.,lower-row['lowbit_fraction']),above_soft_upper=max(0.,row['lowbit_fraction']-upper))
    csv_path=dest/(stem+'.csv');write_csv(csv_path,rows)
    lines=[f'# V{version} {bits}-bit layerwise MLP neuron allocation','',f'Run: `{run}`',f'Scope: {label}. Target whole-model storage saving: {target:.0%}; actual saving: {actual:.6%}.','',
        'Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. '+('The orange curve shows recorded initialization in the same panel as the final-count bars.' if initial is not None else 'Initial allocations were not saved separately, so initial counts and differences are unavailable.')+(' V15.0 uses a shared eight-task calibration checkpoint; this is the same checkpoint evaluated on ARC-C, not an ARC-C-specific calibration.' if version=='15.0' else ''),'',
        f'![Recorded final low-bit neuron counts]({png.name})','', '| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |','| --- | --- | --- | --- | --- | --- |']
    lines += [f"| {r['layer']} | {r['initial_lowbit_neurons']} | {r['lowbit_neurons']} | {r['bf16_neurons']} | {r['lowbit_fraction']:.2%} | {r['final_minus_initial']} |" for r in rows]
    lines += ['',f'[CSV data]({csv_path.name}) · [PDF figure]({pdf.name})','',f'Source: `{source.relative_to(ROOT)}`.']
    if soft_reference is not None:
        lines+=['',f"Preferred MLP low-bit fraction per layer: {lower:.4%} to {upper:.4%}; reference fraction: {soft_reference['center']:.4%}. Final soft-bound penalty: {result.get('final_soft_penalty','unavailable')}. Bounds are soft preferences; actual deviations are retained in the CSV."]
    md=dest/(stem+'.md');md.write_text('\n'.join(lines)+'\n')
    summary=dict(dataset=task,target_saving=target,recorded_layers=len(rows),compression_complete=True,minimum=int(final.min()),mean=float(final.mean()),maximum=int(final.max()),std=float(final.std()),spread=int(final.max()-final.min()),total_lowbit_neurons=int(final.sum()),total_original_neurons=int(width.sum()),mean_lowbit_fraction=fraction)
    return rows,summary,png,md

def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--version',choices=('15.0','15.1','15.2','15.3','15.4','15.5'),default='15.1');parser.add_argument('--run',required=True);parser.add_argument('--bits',type=int,choices=(1,2),default=1);parser.add_argument('--dataset',choices=TASKS,default='arcc',help='Export only this dataset; ARC-C by default')
    args=parser.parse_args(argv)
    if args.version=='15.0' and args.bits!=2:parser.error('Preserved V15.0 campaign uses INT2')
    family='stripv15' if args.version=='15.0' else (('stripv15_1_1bit' if args.bits==1 else 'stripv15_1') if args.version=='15.1' else f"stripv{args.version.replace('.', '_')}_{args.bits}bit")
    base=ROOT/'outputs'/family/'Qwen3-4B';dest=ROOT/'logs/summaries'/family/'Qwen3-4B'/args.run/'figures';dest.mkdir(parents=True,exist_ok=True)
    cases=[]
    if args.version=='15.0':
        for target in TARGETS:
            source=base/('save_'+format(target,'.6g').replace('.','p'))/args.run/'budget.json'
            if source.exists():cases.append((args.dataset,target,source))
    else:
        for task in (args.dataset,):
            for target in TARGETS:
                source=base/task/f'save_{target:g}'/f'{args.run}_{task}_save_{target:g}'/'compression.json'
                if source.exists():cases.append((task,target,source))
    if not cases:raise ValueError('No completed compression records found')
    all_rows=[];summaries=[];exports=[]
    for task,target,source in cases:
        rows,summary,png,md=export_case(source,dest,args.version,task,target,args.run,args.bits);all_rows.extend(rows);summaries.append(summary);exports.append((task,target,png,md))
    write_csv(dest/'layerwise_neuron_counts.csv',all_rows);write_csv(dest/'neuron_allocation_summary.csv',summaries)
    preview=next((p for p in exports if p[0]==args.dataset and p[1]==.2),exports[0])
    stamp=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')
    lines=[f'# V{args.version} {args.bits}-bit layerwise neuron allocation','',f'Run: `{args.run}`',f'Snapshot: {stamp}','',
        'Single-panel final-count bars use the same absolute count scale across versions; no lower initialization or difference panel is included. Every chart uses recorded committed counts from a completed compression artifact. An absent chart means the compression record is not yet complete. Official accuracy evaluation may still be running. Recorded initial counts are shown when present; missing initial counts are explicitly marked unavailable.','',
        f'![Per-layer final low-bit neuron counts]({preview[2].name})','',
        '| Dataset scope | Storage saving target | Minimum neurons | Maximum neurons | Low-bit neuron fraction | Chart | Table and data |','| --- | --- | --- | --- | --- | --- | --- |']
    for (task,target,png,md),summary in zip(exports,summaries):
        label=LABELS[task]+(' (shared calibration)' if args.version=='15.0' else '');lines.append(f"| {label} | {target:.0%} | {summary['minimum']} | {summary['maximum']} | {summary['mean_lowbit_fraction']:.3%} | [PNG]({png.name}) | [Table, CSV and PDF]({md.name}) |")
    lines += ['','Aggregate data: [Per-layer CSV](layerwise_neuron_counts.csv), [Summary CSV](neuron_allocation_summary.csv).']
    (dest/'neuron_allocation.md').write_text('\n'.join(lines)+'\n')
    removed=[]
    # Restrict this derivative figure collection to the requested dataset.
    for old in dest.glob('*_layerwise_lowbit_neurons.*'):
        if not old.name.startswith(args.dataset+'_') and old.suffix in ('.png','.pdf','.md','.csv'):
            old.unlink();removed.append(str(old))
    # Only remove the superseded aggregate images after all replacements exist.
    for name in ('layerwise_lowbit_neuron_counts.png','layerwise_lowbit_neuron_counts.pdf'):
        old=dest/name
        if old.exists():old.unlink();removed.append(str(old))
    print(json.dumps(dict(version=args.version,bits=args.bits,charts=len(exports),index=str(dest/'neuron_allocation.md'),removed=removed),indent=2))

if __name__=='__main__':main()

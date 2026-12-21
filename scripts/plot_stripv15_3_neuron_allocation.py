"""Export recorded V15.3 initial/final low-bit neuron counts without using a GPU."""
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
LABELS=dict(arcc='ARC-C',arce='ARC-E',boolq='BoolQ',hellaswag='HellaSwag',obqa='OBQA',piqa='PIQA',siqa='SIQA',winogrande='Winogrande')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--dataset',choices=LABELS,default='arcc')
    parser.add_argument('--saving',type=float,default=.2)
    args=parser.parse_args();family='stripv15_3_1bit'
    source=ROOT/'outputs'/family/'Qwen3-4B'/args.dataset/f'save_{args.saving:g}'/f'{args.run}_{args.dataset}_save_{args.saving:g}'/'compression.json'
    if not source.exists():raise FileNotFoundError('A completed compression record is required: '+str(source))
    result=json.loads(source.read_text());layers=sorted(result['layers'],key=lambda r:r['layer'])
    if result['settings']['bits']!=1:raise ValueError('This plot is for recorded one-bit allocations')
    x=np.array([r['layer'] for r in layers]);initial=np.array([r['initial_lowbit_count'] for r in layers]);final=np.array([r['lowbit_count'] for r in layers]);high=np.array([r['bf16_count'] for r in layers]);width=final+high
    if len(layers)!=36 or not np.array_equal(x,np.arange(36)) or not np.all(width==9728):raise ValueError('Expected a complete 36-layer Qwen3-4B allocation')
    delta=final-initial;dest=ROOT/'logs/summaries'/family/'Qwen3-4B'/args.run/'figures';dest.mkdir(parents=True,exist_ok=True)
    stem=f'{args.dataset}_save_{args.saving:g}_layerwise_lowbit_neurons'
    figure=Figure(figsize=(17,6.4),layout='constrained');ax=figure.subplots()
    bars=ax.bar(x,final,width=.74,color='#3477B8',label='Final 1-bit neuron count',zorder=3)
    ax.plot(x,initial,color='#D87917',linestyle='--',marker='.',markersize=4,linewidth=1.3,label='Initial global-prefix count',zorder=4)
    ax.axhline(int(width[0]),color='#777777',linewidth=1,linestyle=':',label='Original width: 9,728 neurons')
    for bar,value in zip(bars,final):ax.annotate(f'{value:,}',(bar.get_x()+bar.get_width()/2,value),xytext=(0,5),textcoords='offset points',ha='center',va='bottom',rotation=90,fontsize=8)
    ax.set(ylabel='MLP neurons assigned to 1-bit',ylim=(0,int(width[0])*1.15),xlim=(-.7,35.7));ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=6));ax.grid(axis='y',alpha=.22,zorder=0);ax.legend(loc='upper right',fontsize=9,ncol=2)
    right=ax.secondary_yaxis('right',functions=(lambda count:count*100/width[0],lambda pct:pct*width[0]/100));right.set_ylabel('Fraction of layer MLP neurons (%)');right.set_yticks([0,25,50,75,100])
    ax.set_xlabel('Decoder layer index (zero-based)');ax.set_xticks(x)
    fraction=float(final.sum()/width.sum());actual=result['actual_savings']
    figure.suptitle(f"V15.3 1-bit MLP allocation | {LABELS[args.dataset]} | {args.saving:.0%} whole-model storage saving target\nActual storage saving: {actual:.3%}; selected MLP neurons: {fraction:.2%}; counts refer to quantized neurons, not deleted neurons",fontsize=13)
    png=dest/(stem+'.png');pdf=dest/(stem+'.pdf');figure.savefig(png,dpi=180);figure.savefig(pdf)
    rows=[dict(layer=int(i),original_neurons=int(w),initial_1bit_neurons=int(a),final_1bit_neurons=int(b),bf16_neurons=int(h),final_1bit_fraction=float(b/w),kl_repair_count_change=int(d)) for i,w,a,b,h,d in zip(x,width,initial,final,high,delta)]
    csv_path=dest/(stem+'.csv')
    with csv_path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    stamp=datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')
    lines=['# V15.3 layerwise 1-bit MLP neuron allocation','',f'Run: `{args.run}`',f'Snapshot: {stamp}',f'Dataset: {LABELS[args.dataset]}. Whole-model storage saving target: {args.saving:.0%}; actual saving: {actual:.6%}.','',
        'The completed compression record supplies all 36 initial and final layer counts. Official task evaluation can still be in progress. Each selected neuron uses 1-bit Gate/Up rows and its matching Down column; it remains in the model. Activations and unselected weights keep their original execution precision.','',
        f'Total final low-bit neurons: {int(final.sum()):,} / {int(width.sum()):,} ({fraction:.3%}). The whole-model saving target is not the selected-neuron fraction.','',f'![Final and initial low-bit neuron counts]({png.name})','',
        '| Layer | Initial 1-bit neurons | Final 1-bit neurons | BF16 neurons | Final 1-bit fraction | Final minus initial |','| --- | --- | --- | --- | --- | --- |']
    lines += [f"| {r['layer']} | {r['initial_1bit_neurons']} | {r['final_1bit_neurons']} | {r['bf16_neurons']} | {r['final_1bit_fraction']:.2%} | {r['kl_repair_count_change']:+d} |" for r in rows]
    lines += ['',f'[CSV data]({csv_path.name}) · [PDF figure]({pdf.name})','',f'Source: `{source.relative_to(ROOT)}`.']
    md=dest/(stem+'.md');md.write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(png=str(png),pdf=str(pdf),csv=str(csv_path),markdown=str(md),min_final=int(final.min()),max_final=int(final.max()),total_final=int(final.sum()),changed_layers=[int(i) for i,d in zip(x,delta) if d]),indent=2))

if __name__=='__main__':main()

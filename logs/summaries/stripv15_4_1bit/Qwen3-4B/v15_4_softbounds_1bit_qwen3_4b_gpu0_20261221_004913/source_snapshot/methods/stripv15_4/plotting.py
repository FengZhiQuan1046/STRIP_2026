"""Single-panel ARC-C low-bit counts with target-conditioned soft guide lines."""
def plot_allocation(result,scores,directory):
    from pathlib import Path
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    import numpy as np
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    rows=result['layers'];x=np.array([r['layer'] for r in rows]);counts=np.array([r['lowbit_count'] for r in rows]);initial=np.array([r['initial_lowbit_count'] for r in rows]);width=rows[0]['lowbit_count']+rows[0]['bf16_count'];ref=result['allocation']['reference']
    fig=Figure(figsize=(17,6.4),layout='constrained');ax=fig.subplots()
    bars=ax.bar(x,counts,color='#3477B8',label='Final low-bit neuron count')
    ax.plot(x,initial,'.--',color='#D87917',label='Before KL repair')
    ax.axhspan(ref['lower']*width,ref['upper']*width,color='#15936d',alpha=.12,label='Target-conditioned soft range')
    ax.axhline(width,color='#777777',linestyle=':',label=f'Original width: {width:,}')
    for b,n in zip(bars,counts):ax.annotate(f'{n:,}',(b.get_x()+b.get_width()/2,n),xytext=(0,5),textcoords='offset points',ha='center',rotation=90,fontsize=8)
    ax.set(xlabel='Decoder layer index (zero-based)',ylabel='MLP neurons assigned to low-bit',ylim=(0,width*1.15));ax.set_xticks(x);ax.grid(axis='y',alpha=.2);ax.legend(loc='upper right',ncol=2)
    right=ax.secondary_yaxis('right',functions=(lambda n:100*n/width,lambda pct:pct*width/100));right.set_ylabel('Fraction of layer MLP neurons (%)')
    fig.suptitle(f"V15.4 target-conditioned soft bounds | ARC-C | {result['settings']['savings']:.0%} whole-model saving target\nINT{result['settings']['bits']}; actual saving {result['actual_savings']:.4%}; soft range {ref['lower']:.2%}-{ref['upper']:.2%}")
    fig.savefig(directory/'allocation.png',dpi=180);fig.savefig(directory/'allocation.pdf')
    (directory/'allocation.md').write_text('# V15.4 ARC-C target-conditioned soft bounds\n\n![Recorded neuron allocation](allocation.png)\n')

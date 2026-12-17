"""Plot measured attention pruning structure and forward-memory comparisons."""
import argparse,csv,json
from pathlib import Path
from matplotlib.figure import Figure

def plot(root):
    root=Path(root);d=json.loads((root/'benchmark.json').read_text());layers=d['attention_pruning']['layers']
    with (root/'attention_heads_by_layer.csv').open('w') as f:
        fields=['layer','original_q_heads','remaining_q_heads','original_kv_heads','remaining_kv_heads','joint_pruning_block_relative_squared_error']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:r[k] for k in fields} for r in layers])
    fig=Figure(figsize=(14,7));axes=fig.subplots(2,1)
    for ax,prefix,title in zip(axes,['q','kv'],['Query heads','Key/value heads']):
        xs=[r['layer'] for r in layers];kept=[r[f'remaining_{prefix}_heads'] for r in layers]
        deleted=[r[f'original_{prefix}_heads']-k for r,k in zip(layers,kept)]
        ax.bar(xs,kept,label='Retained',color='#377eb8');ax.bar(xs,deleted,bottom=kept,label='Pruned',color='#e41a1c')
        ax.set(xlabel='Layer',ylabel=title);ax.legend();ax.grid(axis='y',alpha=.2)
    fig.suptitle('STRIPv13 | Global 25% head-group pruning; adaptive layer allocation')
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(root/'attention_heads_by_layer.png',dpi=180)
    rows=d['measurements'];cases=sorted({(r['batch'],r['sequence_length']) for r in rows})
    backends=['tile_dequant','group_dot','group_dot_fused_add']
    fig=Figure(figsize=(14,5));axes=fig.subplots(1,len(cases))
    for ax,(batch,seq) in zip(axes,cases):
        for j,backend in enumerate(backends):
            vals=[next(r['peak_cuda_allocated_bytes']/2**30 for r in rows if r['attention_pruned']==state
                and r['backend']==backend and r['batch']==batch and r['sequence_length']==seq) for state in [False,True]]
            ax.bar([j-.18,j+.18],vals,width=.34,color=['#777777','#377eb8'])
        ax.set_xticks(range(3),['Tile dequant','Group dot','Group dot\n+ fused add'])
        ax.set_title(f'Batch {batch}, sequence {seq}');ax.set_ylabel('Process peak CUDA allocated (GiB)');ax.grid(axis='y',alpha=.2)
    fig.suptitle('STRIPv13 | Forward peak memory | gray: MLP only; blue: + attention pruning')
    fig.tight_layout(rect=(0,0,1,.93));fig.savefig(root/'memory_comparison.png',dpi=180)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');plot(p.parse_args().root)

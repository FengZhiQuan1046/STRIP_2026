"""GPU0 pilot: same mixed MLP, attention on/off, three W4 execution variants."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,csv,json,statistics,time
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
from run_stripv13 import CalibrationModel,calibration
from methods.stripv13.stripv13_eval import CACHE, task_for
from methods.stripv11.stripv11_select import collect_many, token_catalog, scores, neuron_scores
from methods.stripv11.stripv11_layers import SplitPrecisionMLP, tensor_bytes
from methods.stripv11.stripv11_budget import allocate
from methods.stripv13.stripv13_attention import prune
from accel.integration import accelerated


def save(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


@torch.no_grad()
def prepare_mlp(base,guide,tok,rank,ratio,artifact):
    """Fast calibration pilot of V11's scoring; randomized SVD is explicitly recorded."""
    wrapper=CalibrationModel(base);device=base.device
    args=SimpleNamespace(stripv11_format_coverage=.8,stripv11_min_enrichment=1.,stripv11_min_stability=0.)
    embedding=base.get_input_embeddings().weight
    vocab=min(len(embedding),len(tok))
    fmt=[r['token_id'] for r in token_catalog(tok,vocab,['newline','colon','stopwords'])]
    ref=torch.randperm(vocab,generator=torch.Generator().manual_seed(26352))[:512].tolist()
    blocks={f'model.layers.{i}.mlp':layer.mlp for i,layer in enumerate(base.model.layers)}
    records=collect_many(wrapper,{name:module for name,module in blocks.items()},guide,device,fmt,8,64)
    rows=[];orders=[]
    for i,(name,block) in enumerate(blocks.items()):
        def svd(w):
            u,s,v=torch.svd_lowrank(w.float(),q=min(rank,min(w.shape)),niter=2)
            return u,s,v.T
        up=svd(block.up_proj.weight);down=svd(block.down_proj.weight)
        info=scores(block,up,down,records[name],embedding,fmt,ref,args)
        ns=neuron_scores(block,up,down,info,records.pop(name))
        rows.append(dict(layer=i,width=block.up_proj.out_features,priority=ns['layer_allocation_priority']))
        orders.append(ns['order']);del up,down,info,ns
        print(json.dumps(dict(event='mlp_calibration',layer=i,rank=rank),indent=2),flush=True)
    widths,budget=allocate([r['width'] for r in rows],[r['priority'] for r in rows],ratio,64,64,round_target=True)
    partitions=[]
    for i,(layer,width,order) in enumerate(zip(base.model.layers,widths,orders)):
        original=layer.mlp
        layer.mlp=SplitPrecisionMLP(original,order[:width],group_size=64,clip=1.)
        partitions.append(dict(layer=i,int4_indices=order[:width],int4_width=width,original_width=rows[i]['width']))
        del original
    artifact.mkdir(parents=True,exist_ok=True);save(artifact/'mlp_partitions.json',partitions)
    return dict(**budget,calibration='V11 scoring with seeded randomized rank-'+str(rank)+' SVD; original-model guide pass',
                candidate_search=False,quantization_clip=1.,pilot=True,
                distinction='New pilot representation; not a reconstruction of the historical full-SVD V13 run')


@torch.no_grad()
def measure(fn,warmup,repeats):
    for _ in range(warmup):fn()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    values=[]
    for _ in range(repeats):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record();out=fn();end.record();end.synchronize()
        values.append(start.elapsed_time(end));del out
    return dict(latency_ms=statistics.median(values),mean_ms=statistics.mean(values),
        min_ms=min(values),max_ms=max(values),repeat_ms=values,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--model',default='Qwen/Qwen3-4B')
    p.add_argument('--ratio',type=float,default=.5);p.add_argument('--attention-fraction',type=float,default=.25)
    p.add_argument('--rank',type=int,default=32);p.add_argument('--warmup',type=int,default=3);p.add_argument('--repeats',type=int,default=9)
    opts=p.parse_args();set_seed(25252);torch.set_num_threads(4)
    root=Path('logs/summaries/stripv13/attention_latency')/opts.run;root.mkdir(parents=True,exist_ok=True)
    art=Path('npz_artifacts/stripv13_attention')/opts.run;art.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(opts.model,cache_dir=str(CACHE),local_files_only=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    tok.padding_side='left'
    guide=calibration(task_for('arcc'),tok,16,25252,128)
    base=AutoModelForCausalLM.from_pretrained(opts.model,cache_dir=str(CACHE),local_files_only=True,
        torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
    base.config.use_cache=False
    print(json.dumps(dict(event='loaded',model=opts.model,layers=len(base.model.layers)),indent=2),flush=True)
    budget=prepare_mlp(base,guide,tok,opts.rank,opts.ratio,art)
    config=dict(version='v13_attention_latency',**vars(opts),mlp=budget,
        timing='CUDA events after warmup; GPU0 experiment workers paused; compilation excluded',
        workload='causal LM prefill, use_cache=False, logits_to_keep=1; not a GISP full-test latency',
        same_weights_between_backends=True,input_activation_dtype='BF16',integer_activation_quantization=False,
        backend_numerics='Post-dot scaling skips BF16 weight-rounding before dot; not bitwise equivalent to tile_dequant')
    save(root/'run_config.json',config)
    token_source=torch.cat([b['input_ids'][0] for b in guide]).cuda()
    cases=[(1,128),(1,512),(4,128)]
    inputs={}
    for batch,seq in cases:
        data=token_source.repeat((batch*seq+len(token_source)-1)//len(token_source))[:batch*seq].view(batch,seq)
        inputs[(batch,seq)]=dict(input_ids=data,attention_mask=torch.ones_like(data),use_cache=False,logits_to_keep=1)
    backends=['tile_dequant','group_dot','group_dot_fused_add'];rows=[];pruning=None
    for pruned in [False,True]:
        if pruned:
            pruning=prune(base,guide,tok,opts.attention_fraction,root,max_positions=64,artifact_dir=art)
            save(root/'attention_pruning.json',pruning)
            torch.cuda.empty_cache()
        reference={}
        for backend in backends:
            print(json.dumps(dict(event='benchmark_backend',attention_pruned=pruned,backend=backend),indent=2),flush=True)
            with accelerated(base,w4_backend=backend) as report:
                for batch,seq in cases:
                    kwargs=inputs[(batch,seq)]
                    actual=base(**kwargs).logits.detach().float().cpu()
                    if backend=='tile_dequant':reference[(batch,seq)]=actual
                    other=reference[(batch,seq)]
                    metrics=measure(lambda:base(**kwargs).logits,opts.warmup,opts.repeats)
                    row=dict(attention_pruned=pruned,backend=backend,batch=batch,sequence_length=seq,
                        input_tokens=batch*seq,model_tensor_bytes=tensor_bytes(base),
                        logits_relative_l2=float((actual-other).norm()/other.norm().clamp_min(1e-30)),
                        logits_max_abs_error=float((actual-other).abs().max()),
                        last_token_argmax_agreement=float((actual.argmax(-1)==other.argmax(-1)).float().mean()),
                        **metrics)
                    rows.append(row);save(root/'benchmark.json',dict(config=config,attention_pruning=pruning,measurements=rows))
                    print(json.dumps(dict(event='measurement',**row),indent=2),flush=True)
    table=[]
    for row in rows:
        ref=next(r for r in rows if r['attention_pruned']==row['attention_pruned'] and r['batch']==row['batch']
                 and r['sequence_length']==row['sequence_length'] and r['backend']=='tile_dequant')
        before=next(r for r in rows if not r['attention_pruned'] and r['batch']==row['batch']
                 and r['sequence_length']==row['sequence_length'] and r['backend']==row['backend'])
        table.append({k:v for k,v in row.items() if k!='repeat_ms'}|dict(
            speedup_vs_tile_dequant=ref['latency_ms']/row['latency_ms'],
            latency_change_vs_tile_dequant_pct=100*(row['latency_ms']/ref['latency_ms']-1),
            speedup_from_attention_pruning=before['latency_ms']/row['latency_ms']))
    with (root/'latency_comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    from matplotlib.figure import Figure
    fig=Figure(figsize=(14,5));axes=fig.subplots(1,len(cases))
    for ax,(batch,seq) in zip(axes,cases):
        for j,backend in enumerate(backends):
            vals=[next(r['latency_ms'] for r in rows if r['attention_pruned']==state and r['backend']==backend
                       and r['batch']==batch and r['sequence_length']==seq) for state in [False,True]]
            ax.bar([j-.18,j+.18],vals,width=.34,color=['#777777','#377eb8'])
        ax.set_xticks(range(3),['Tile dequant','Group dot','Group dot\n+ fused add'])
        ax.set_title(f'Batch {batch}, sequence {seq}');ax.set_ylabel('Forward latency (ms)');ax.grid(axis='y',alpha=.2)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color='#777777',label='MLP compression only'),Patch(color='#377eb8',label='+ attention pruning')],loc='upper center',ncol=2)
    fig.tight_layout(rect=(0,0,1,.9));fig.savefig(root/'latency_comparison.png',dpi=180)
    from accel.plot_attention_benchmark import plot
    plot(root)
    print(json.dumps(dict(event='finished',results=str(root)),indent=2),flush=True)

if __name__=='__main__':main()

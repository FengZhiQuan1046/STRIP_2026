"""Progressive QK/VO structural pruning plus channel-coupled BF16/INT4 MLPs."""
import copy,math,time
from dataclasses import asdict
import torch
from torch import nn
from transformers.activations import ACT2FN
from stripv11_layers import SmallMLP,PackedW4Linear,tensor_bytes
from .allocation import geometry,compile_attention
from .calibration import capture,probe_error
from .progressive import widths,full_specs,channel_order,fit_attention_output


class HybridMLP(nn.Module):
    """Original-width disjoint channel branches; Gate/Up/Down share memberships."""
    def __init__(self,source,indices,group_size=64,fused=True):
        super().__init__();m=source.up_proj.out_features;d=source.up_proj.in_features
        ids=sorted(map(int,indices));chosen=set(ids)
        if len(ids)!=len(chosen) or any(i<0 or i>=m for i in ids):raise ValueError('Invalid MLP INT4 channels')
        high=[i for i in range(m) if i not in chosen]
        self.intermediate_size=m;self.hidden_size=d;self.int4_count=len(ids);self.group_size=group_size;self.fused=fused
        self.activation='silu' if 'silu' in type(source.act_fn).__name__.lower() else type(source.act_fn).__name__.lower()
        if self.activation not in ACT2FN:raise ValueError('Unsupported hybrid MLP activation')
        self.int4_mlp=SmallMLP(source,ids,4,group_size) if ids else None
        self.bf16_mlp=SmallMLP(source,high,16,group_size) if high else None
        self.register_buffer('down_bias',None if source.down_proj.bias is None else source.down_proj.bias.detach().clone())
        self.gate_bias=source.gate_proj.bias is not None;self.up_bias=source.up_proj.bias is not None
        self.requires_grad_(False)

    def projection(self,module,x):
        if isinstance(module,PackedW4Linear) and x.is_cuda and self.fused:
            from accel.v14_w4a16 import linear
            return linear(x,module.packed,module.scales,module.in_features,module.group_size)
        return module(x)

    def forward(self,x):
        result=None
        for branch in (self.bf16_mlp,self.int4_mlp):
            if branch is None:continue
            gate=self.projection(branch.gate_proj,x);up=self.projection(branch.up_proj,x)
            if branch.gate_bias is not None:gate=gate+branch.gate_bias
            if branch.up_bias is not None:up=up+branch.up_bias
            y=self.projection(branch.down_proj,branch.act_fn(gate)*up)
            result=y if result is None else result+y
        return result if self.down_bias is None else result+self.down_bias

    def spec(self):
        return dict(hidden_size=self.hidden_size,intermediate_size=self.intermediate_size,int4_count=self.int4_count,
            group_size=self.group_size,fused=self.fused,activation=self.activation,gate_bias=self.gate_bias,
            up_bias=self.up_bias,down_bias=self.down_bias is not None)

    @classmethod
    def from_spec(cls,spec,device,dtype):
        source=nn.Module();d=spec['hidden_size'];m=spec['intermediate_size']
        source.gate_proj=nn.Linear(d,m,bias=spec['gate_bias'],device=device,dtype=dtype)
        source.up_proj=nn.Linear(d,m,bias=spec['up_bias'],device=device,dtype=dtype)
        source.down_proj=nn.Linear(m,d,bias=spec['down_bias'],device=device,dtype=dtype)
        source.act_fn=ACT2FN[spec['activation']]
        return cls(source,list(range(spec['int4_count'])),spec['group_size'],spec['fused'])


def savings_table(mlp,group_size):
    """Exact branch storage including Down's subset-dependent group padding."""
    d=mlp.up_proj.in_features;m=mlp.up_proj.out_features;b=mlp.up_proj.weight.element_size()
    original=tensor_bytes(mlp);gd=math.ceil(d/group_size);packed=group_size//2+4
    bias=sum(p.bias.numel()*p.bias.element_size() for p in (mlp.gate_proj,mlp.up_proj,mlp.down_proj) if p.bias is not None)
    return [0]+[original-(3*d*(m-n)*b+2*n*gd*packed+d*math.ceil(n/group_size)*packed+bias) for n in range(1,m+1)]


def attention_bytes(attn,rq,rv):
    dim,nq,nkv=geometry(attn);d=attn.q_proj.in_features;b=attn.q_proj.weight.element_size()
    size=d*(nq+nkv)*(rq+rv)*b+rq*8
    for name,n in [('q_proj',nq*rq),('k_proj',nkv*rq),('v_proj',nkv*rv),('o_proj',d)]:
        bias=getattr(attn,name).bias
        if bias is not None:size+=n*bias.element_size()
    for name in ('q_norm','k_norm'):
        norm=getattr(attn,name,None)
        if norm is not None and hasattr(norm,'weight'):size+=rq*norm.weight.element_size()
    # Full width is kept as the original module, with no extra rotary-index buffer.
    return tensor_bytes(attn) if rq==rv==dim else size


def count_for(table,required):
    if required<=0:return 0
    feasible=[(value-required,n) for n,value in enumerate(table) if value>=required]
    return min(feasible)[1] if feasible else None


@torch.no_grad()
def compress_hybrid(model,guide,settings,*,tokenizer=None,progress=None):
    from .runtime import sections
    if any(isinstance(m,HybridMLP) for m in model.modules()):raise ValueError('Use a fresh checkpoint per hybrid target')
    start=time.perf_counter();layers=model.model.layers;before=sections(model)
    target=math.floor((1-settings.savings)*before['total_bytes'])
    def emit(event,**fields):
        if progress:progress(dict(event=event,algorithm='hybrid_qkvo_prune_mlp_w4_v1',**fields))
    if getattr(guide,'gisp_all_options',False):guide.reset_cache()
    emit('capture_layer_allocation_guide')
    initial=capture(model,guide,tokenizer,max_positions=settings.max_positions,probes=settings.probe_examples)
    weights=[];capacities=[];tables=[]
    for i,layer in enumerate(layers):
        table=savings_table(layer.mlp,settings.quant_group_size);tables.append(table)
        low=min(widths(layer.self_attn.head_dim,settings))
        capacities.append(tensor_bytes(layer.self_attn)-attention_bytes(layer.self_attn,low,low)+max(table))
        _,energy=channel_order(layer.mlp,initial[i]);n=max(1,len(energy)//3)
        block_energy=sum(float(p['target'].float().square().mean()) for p in initial[i]['probes'])/max(1,len(initial[i]['probes']))
        risk=float(energy.sort().values[:n].sum())/(block_energy*layer.mlp.down_proj.out_features+1e-30)
        weights.append(max(1e-12,risk))
    if before['total_bytes']-target>sum(capacities):raise ValueError('Hybrid global byte target is infeasible')
    median=sorted(weights)[len(weights)//2]
    weights=[(tensor_bytes(l.self_attn)+tensor_bytes(l.mlp))*max(.5,min(2.,math.sqrt(median/v))) for l,v in zip(layers,weights)]
    del initial
    metadata=[];memberships=[];deus={p:dict(original=0,removed=0) for p in 'qkvo'}
    for i,layer in enumerate(layers):
        emit('capture_progressive_hybrid_layer',layer=i)
        record=capture(model,guide,tokenizer,indices=[i],max_positions=settings.max_positions,probes=settings.probe_examples)[i]
        selection=dict(record)
        if len(record['probes'])>=2:selection['probes']=record['probes'][max(1,len(record['probes'])//2):]
        pilot=dict(record,probes=record['probes'][:min(2,len(record['probes']))])
        attn,mlp=layer.self_attn,layer.mlp;dim,nq,nkv=geometry(attn);table=tables[i]
        remaining=max(0,tensor_bytes(model)-target)
        required=max(remaining-sum(capacities[i+1:]),min(capacities[i],math.ceil(remaining*weights[i]/sum(weights[i:]))))
        required=max(0,required)
        original=tensor_bytes(attn)+tensor_bytes(mlp);order,_=channel_order(mlp,record)
        # At most five hardware-aligned widths per axis; pilot-screen then fully
        # validate the best three. No official-task evaluation inside this search.
        grid=widths(dim,settings)
        if len(grid)>5:grid=sorted(set([grid[0],grid[1],grid[len(grid)//2],grid[-2],grid[-1]]),reverse=True)
        specs=full_specs(attn,i);cache={};best=[];traces=[];skipped=[]
        try:
            for rq in grid:
                for rv in grid:
                    if settings.couple_score_value and rq!=rv:continue
                    asaving=tensor_bytes(attn)-attention_bytes(attn,rq,rv)
                    # Exclude severe overcompression when MLP cannot add bytes back.
                    if asaving>required+max(1,before['total_bytes']*settings.tolerance/len(layers)):continue
                    count=count_for(table,max(0,required-asaving))
                    if count is None:continue
                    if asaving+table[count]-required>max(1,before['total_bytes']*settings.tolerance/len(layers)):continue
                    keep=order[-count:].tolist() if count else []
                    if rq==rv==dim:
                        candidate=copy.deepcopy(attn)
                        detail=dict(layer=i,original_head_dim=dim,score_dim=dim,value_dim=dim,original_q_heads=nq,original_kv_heads=nkv)
                    else:
                        candidate,detail=compile_attention(attn,record,specs,alignment=settings.head_alignment,
                            min_dim=settings.min_head_dim,couple=False,temperature=settings.temperature,
                            score_dim=rq,value_dim=rv,decomposition_cache=cache)
                        # Avoid silently deploying the slow math fallback.
                        candidate.require_fused=next(model.parameters()).is_cuda
                    low=HybridMLP(mlp,keep,settings.quant_group_size,settings.quant_fused) if count else mlp
                    layer.self_attn,layer.mlp=candidate,low
                    try:error=probe_error(layer,pilot)
                    except RuntimeError as exc:
                        if 'No fused SDPA backend' not in str(exc):raise
                        skipped.append(dict(score_dim=rq,value_dim=rv,reason=str(exc)));continue
                    finally:layer.self_attn,layer.mlp=attn,mlp
                    size=tensor_bytes(candidate)+tensor_bytes(low)
                    if size>original-required:raise AssertionError('Hybrid candidate missed its allocated byte target')
                    if error is None or not math.isfinite(error):continue
                    detail.update(mlp_int4_channels=count,pilot_error=error,saved_bytes=original-size)
                    traces.append(dict(score_dim=rq,value_dim=rv,int4_channels=count,pilot_error=error,saved_bytes=original-size))
                    best.append((error,candidate,low,detail,keep));best.sort(key=lambda r:r[0]);best=best[:3]
                    emit('hybrid_candidate',layer=i,**traces[-1])
            if not best:raise ValueError(f'No fused/budget-feasible hybrid candidate at layer {i}')
            finalists=[]
            for _,candidate,low,detail,keep in best:
                layer.self_attn,layer.mlp=candidate,low
                error=probe_error(layer,selection)
                if error is not None and math.isfinite(error):finalists.append((error,candidate,low,dict(detail),keep,False))
                if settings.refit_down and hasattr(candidate,'rope_indices'):
                    fitted=copy.deepcopy(candidate);layer.self_attn=fitted
                    fit_attention_output(layer,record,settings.ridge,settings.max_positions)
                    error=probe_error(layer,selection)
                    if error is not None and math.isfinite(error):finalists.append((error,fitted,low,dict(detail),keep,True))
            if not finalists:raise ValueError('No finite hybrid finalist')
            error,chosen,low,detail,keep,refitted=min(finalists,key=lambda r:r[0]);layer.self_attn,layer.mlp=chosen,low
        except BaseException:
            layer.self_attn,layer.mlp=attn,mlp
            raise
        m=mlp.up_proj.out_features;d=mlp.up_proj.in_features
        allocations=[]
        for name,width in [('gate_proj',d),('up_proj',d),('down_proj',d)]:
            total=m*d;quant=len(keep)*d
            allocations.append(dict(projection='mlp.'+name,int4_weight_count=quant,total_weight_count=total,
                int4_rows=len(keep) if name!='down_proj' else None,total_rows=m if name!='down_proj' else d,
                partition='intermediate channels (Down columns)' if name=='down_proj' else 'intermediate channels (rows)'))
        for name in ('q_proj','k_proj','v_proj','o_proj'):
            p=getattr(chosen,name)
            allocations.append(dict(projection='self_attn.'+name,int4_weight_count=0,total_weight_count=p.weight.numel(),
                int4_rows=0,total_rows=p.out_features,partition='BF16 structural projection'))
        rq=detail['score_dim'];rv=detail['value_dim']
        for p,n,r in [('q',nq,rq),('k',nkv,rq),('v',nkv,rv),('o',nq,rv)]:
            deus[p]['original']+=n*dim;deus[p]['removed']+=n*(dim-r)
        detail.update(progressive=True,residual_hidden_size=d,mlp_original_width=m,mlp_width=m,mlp_int4_channels=len(keep),
            mlp_int4_fraction=len(keep)/m,retained_mlp_channels=list(range(m)),
            attention_weight_bits=16,attention_output_refit=refitted,precision_allocation=allocations,
            attention_saved_bytes=tensor_bytes(attn)-tensor_bytes(chosen),mlp_saved_bytes=tensor_bytes(mlp)-tensor_bytes(low),
            block_probe_relative_squared_error=error,local_quality_accepted=error<=settings.block_error_threshold,
            mlp_local_quality_accepted=error<=settings.block_error_threshold,hybrid_candidates=traces,
            candidate_count=len(traces),skipped_backends=skipped,validation_probe_examples=len(selection['probes']))
        metadata.append(detail);memberships.append(dict(layer=i,projection='mlp.channels',indices=keep))
        emit('commit_hybrid_layer',layer=i,score_dim=rq,value_dim=rv,mlp_int4_fraction=len(keep)/m,block_error=error)
        if getattr(guide,'gisp_all_options',False):
            emit('advance_cached_prefix',layer=i)
            guide.advance(model,i)
        del cache,record,selection,pilot,best,finalists,attn,mlp
    if getattr(guide,'gisp_all_options',False):guide.reset_cache()
    after=sections(model);actual=1-after['total_bytes']/before['total_bytes']
    if after['total_bytes']>target or actual>settings.savings+settings.tolerance+1e-12:
        raise ValueError(f'Hybrid budget mismatch: requested {settings.savings}, actual {actual}')
    total=sum(v['original'] for v in deus.values());removed=sum(v['removed'] for v in deus.values())
    return dict(version='stripv14',algorithm='hybrid_qkvo_prune_mlp_w4_v1',settings=asdict(settings),
        before=before,after=after,after_attention=dict(after,mlp_bytes=before['mlp_bytes'],total_bytes=after['total_bytes']+before['mlp_bytes']-after['mlp_bytes']),
        requested_savings=settings.savings,actual_savings=actual,target_bytes=target,budget_met=True,layers=metadata,
        source_deus=dict(original=total,removed=removed,by_projection=deus,definition='Executable removed dimensions'),
        source_deu_masks=[],mixed_memberships=memberships,mlp_plan=dict(removed_channels=[0]*len(layers)),
        quality_accepted=all(r['local_quality_accepted'] for r in metadata),mlp_dimensions_preserved=True,
        quality_scope='Training-only pilot/selection; official GISP evaluation unchanged',compression_seconds=time.perf_counter()-start)

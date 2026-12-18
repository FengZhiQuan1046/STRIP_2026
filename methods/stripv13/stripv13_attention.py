"""Global GQA group pruning coupled to the already-compressed MLP's output directions."""
import math,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from methods.stripv11.stripv11_select import token_catalog, sample_positions


def _linear_slice(source,indices,axis):
    idx=torch.tensor(indices,device=source.weight.device,dtype=torch.long)
    weight=source.weight.index_select(axis,idx).detach().contiguous()
    result=nn.Linear(weight.shape[1],weight.shape[0],bias=source.bias is not None,
                     device=weight.device,dtype=weight.dtype)
    result.weight=nn.Parameter(weight,requires_grad=False)
    if source.bias is not None:
        bias=source.bias.index_select(0,idx) if axis==0 else source.bias
        result.bias=nn.Parameter(bias.detach().clone(),requires_grad=False)
    return result


@torch.no_grad()
def physical_prune(attention,removed):
    """Remove complete KV groups and matching Q rows/O columns; preserve head_dim/RoPE."""
    dim=attention.head_dim
    kv=attention.k_proj.out_features//dim;q=attention.q_proj.out_features//dim
    if q%kv:raise ValueError('Nonuniform Q/KV mapping')
    ratio=q//kv;removed=sorted(set(map(int,removed)))
    if any(g<0 or g>=kv for g in removed) or len(removed)>=kv:raise ValueError('Invalid removal set')
    keep=[g for g in range(kv) if g not in removed]
    if not removed:return dict(original_kv_heads=kv,remaining_kv_heads=kv,original_q_heads=q,remaining_q_heads=q,removed_groups=[])
    qids=[h*dim+j for g in keep for h in range(g*ratio,(g+1)*ratio) for j in range(dim)]
    kids=[g*dim+j for g in keep for j in range(dim)]
    attention.q_proj=_linear_slice(attention.q_proj,qids,0)
    attention.k_proj=_linear_slice(attention.k_proj,kids,0)
    attention.v_proj=_linear_slice(attention.v_proj,kids,0)
    attention.o_proj=_linear_slice(attention.o_proj,qids,1)
    attention.num_key_value_groups=ratio
    # Supported HF implementations infer heads from projection output shapes.
    if hasattr(attention,'num_heads'):attention.num_heads=len(keep)*ratio
    if hasattr(attention,'num_key_value_heads'):attention.num_key_value_heads=len(keep)
    attention._v13_pruned_groups=removed
    return dict(original_kv_heads=kv,remaining_kv_heads=len(keep),original_q_heads=q,
                remaining_q_heads=len(keep)*ratio,head_dim=dim,removed_groups=removed,
                q_shape=list(attention.q_proj.weight.shape),kv_shape=list(attention.k_proj.weight.shape),
                o_shape=list(attention.o_proj.weight.shape))


@torch.no_grad()
def prune(model,guide,tokenizer,fraction=.25,output=None,max_positions=64,max_layer_fraction=.5,content_weight=1.,artifact_dir=None):
    if not 0<fraction<1 or not 0<max_layer_fraction<1:raise ValueError('Invalid pruning ratio')
    base=getattr(model,'backbone',model);layers=base.model.layers;device=next(base.parameters()).device
    if any(hasattr(l.self_attn,'_v13_pruned_groups') for l in layers):raise ValueError('Attention already pruned')
    records=[dict(h=[],u=[],format=[],weights=[]) for _ in layers];context={};handles=[]
    vocab=min(len(tokenizer),len(base.get_input_embeddings().weight))
    fmt_ids=torch.tensor([r['token_id'] for r in token_catalog(tokenizer,vocab,['newline','colon','stopwords'])],device=device)
    selected={};counts=[0]*len(layers)
    def capture(i,key):
        def hook(module,args):
            if i not in selected:
                mask=context['attention_mask'][0].bool();visible=mask.nonzero().flatten()
                flags=torch.isin(context['input_ids'][0],fmt_ids)
                pos,weights=sample_positions(visible,flags,min(8,max_positions-counts[i]))
                selected[i]=(pos,weights,flags[pos])
            pos,weights,flags=selected[i]
            if not len(pos):return
            records[i][key].append(args[0][0,pos].detach().cpu())
            if key=='u':
                records[i]['format'].append(flags.cpu());records[i]['weights'].append(weights.cpu())
                counts[i]+=len(pos)
        return hook
    try:
        for i,layer in enumerate(layers):
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(capture(i,'h')))
            handles.append(layer.post_attention_layernorm.register_forward_pre_hook(capture(i,'u')))
        for batch in guide:
            if batch['input_ids'].shape[0]!=1:raise ValueError('Attention calibration requires guide batch=1')
            context={k:v.to(device) for k,v in batch.items()};selected.clear()
            base.model(**context,use_cache=False,return_dict=True)
            if all(c>=max_positions for c in counts):break
    finally:
        for h in handles:h.remove()
    candidates=[];layer_data=[]
    for i,(layer,record) in enumerate(zip(layers,records)):
        if not record['u']:raise ValueError('Empty attention calibration')
        h=torch.cat(record['h']).to(device);u=torch.cat(record['u']).to(device)
        fmt=torch.cat(record['format']).to(device);w=torch.cat(record['weights']).to(device);w=w/w.sum()
        norm=layer.post_attention_layernorm(u)
        target=u+layer.mlp(norm)
        if hasattr(layer.mlp,'int4_mlp'):
            signal=layer.mlp.int4_mlp(norm)[fmt].float()
            basis_source='format-position outputs of existing INT4 MLP branch'
        else:
            signal=layer.mlp(norm)[fmt].float();basis_source='format-position outputs of current MLP'
        if len(signal) and bool(signal.square().sum()>0):
            _,s,vh=torch.linalg.svd(signal,full_matrices=False)
            rank=min(16,int(torch.searchsorted(s.square().cumsum(0),.8*s.square().sum()))+1)
            basis=vh[:rank].contiguous()
        else:basis=torch.empty((0,u.shape[-1]),device=device);rank=0
        attn=layer.self_attn;dim=attn.head_dim;kv=attn.k_proj.out_features//dim
        ratio=attn.q_proj.out_features//dim//kv;denom=float((target.float().square().sum(-1)*w).sum().clamp_min(1e-30))
        contributions=[]
        for g in range(kv):
            lo=g*ratio*dim;hi=(g+1)*ratio*dim
            c=F.linear(h[:,lo:hi],attn.o_proj.weight[:,lo:hi]).to(u.dtype)
            contributions.append(c.cpu())
            changed=u-c;pred=changed+layer.mlp(layer.post_attention_layernorm(changed))
            delta=pred.float()-target.float()
            outside=delta-(delta@basis.T)@basis if rank else delta
            err=float((delta.square().sum(-1)*w).sum()/denom)
            semantic=float((outside.square().sum(-1)*w).sum()/denom)
            candidates.append(dict(layer=i,group=g,block_relative_squared_error=err,
                outside_mlp_format_subspace_error=semantic,score=err+content_weight*semantic))
        layer_data.append(dict(u=u.cpu(),target=target.cpu(),w=w.cpu(),contributions=contributions,
            kv=kv,basis_rank=rank,basis_source=basis_source,calibration_positions=len(u)))
        print(json.dumps(dict(event='attention_group_scores',layer=i,groups=kv,basis_rank=rank),indent=2),flush=True)
    total=sum(x['kv'] for x in layer_data);target_count=round(total*fraction)
    limits=[min(x['kv']-1,math.floor(x['kv']*max_layer_fraction)) for x in layer_data]
    if target_count<1:raise ValueError('Pruning fraction rounds to zero groups')
    if target_count>sum(limits):raise ValueError('Global pruning target infeasible under per-layer protection')
    removed=[[] for _ in layers]
    for row in sorted(candidates,key=lambda r:(r['score'],r['layer'],r['group'])):
        i=row['layer']
        if len(removed[i])<limits[i]:removed[i].append(row['group'])
        if sum(map(len,removed))==target_count:break
    rows=[]
    for i,(layer,data) in enumerate(zip(layers,layer_data)):
        u=data['u'].to(device);truth=data['target'].to(device);weights=data['w'].to(device)
        changed=u.clone()
        for g in removed[i]:changed-=data['contributions'][g].to(device)
        pred=changed+layer.mlp(layer.post_attention_layernorm(changed))
        error=float(((pred.float()-truth.float()).square().sum(-1)*weights).sum()/(truth.float().square().sum(-1)*weights).sum().clamp_min(1e-30))
        shape=physical_prune(layer.self_attn,removed[i])
        rows.append(dict(layer=i,**shape,basis_rank=data['basis_rank'],basis_source=data['basis_source'],
                         calibration_positions=data['calibration_positions'],joint_pruning_block_relative_squared_error=error))
    assert sum(map(len,removed))==target_count
    result=dict(version='v13_attention',requested_fraction=fraction,total_original_kv_groups=total,
        removed_kv_groups=target_count,actual_fraction=target_count/total,max_layer_fraction=max_layer_fraction,
        scoring='block output error after current compressed MLP + outside-MLP-format-subspace error',
        guide_only=True,global_adaptive_allocation=True,all_channels_physically_removed=True,
        selection='single-pass independent-group scoring; joint per-layer error recorded, not constrained',layers=rows)
    if output:
        path=Path(output);path.mkdir(parents=True,exist_ok=True)
        (path/'attention_pruning.json').write_text(json.dumps(result,indent=2)+'\n')
        detailed=Path(artifact_dir) if artifact_dir else Path('npz_artifacts')/path.resolve().relative_to(Path.cwd().resolve())
        detailed.mkdir(parents=True,exist_ok=True)
        (detailed/'group_scores.json').write_text(json.dumps(candidates,indent=2)+'\n')
    return result

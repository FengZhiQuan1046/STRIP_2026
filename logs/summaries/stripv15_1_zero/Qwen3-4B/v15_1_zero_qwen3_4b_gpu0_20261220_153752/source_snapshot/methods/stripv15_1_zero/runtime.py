"""Set the exact source-selected Gate/Up rows and Down columns to zero."""
import hashlib,json
import torch
from methods.stripv11.stripv11_layers import tensor_bytes

ALGORITHM='mlp_v15_1_int2_membership_zero_ablation_v1'

@torch.no_grad()
def apply_zero(model,memberships):
    layers=model.model.layers
    if model.config.model_type!='qwen3':raise ValueError('Qwen3 backbone required')
    if any(p.dtype!=torch.bfloat16 for p in model.parameters()):raise ValueError('Fresh BF16 checkpoint required')
    if len(memberships)!=len(layers) or sorted(r['layer'] for r in memberships)!=list(range(len(layers))):
        raise ValueError('Need exactly one membership per original layer')
    # Validate every layer before making any mutation.
    normalized=[]
    for row in sorted(memberships,key=lambda r:r['layer']):
        layer=layers[row['layer']];m=layer.mlp.up_proj.out_features;ids=sorted(row['indices'])
        if len(set(ids))!=len(ids) or any(not isinstance(j,int) or j<0 or j>=m for j in ids):
            raise ValueError('Invalid source channel membership')
        if layer.mlp.gate_proj.out_features!=m or layer.mlp.down_proj.in_features!=m:raise ValueError('MLP geometry mismatch')
        if any(getattr(layer.mlp,n).bias is not None for n in ('gate_proj','up_proj','down_proj')):
            raise ValueError('Expected bias-free Qwen3 MLP')
        normalized.append(dict(layer=row['layer'],indices=ids))
    before=tensor_bytes(model);total_weights=sum(p.numel() for p in model.parameters())
    mlp_weights=sum(p.numel() for layer in layers for p in layer.mlp.parameters())
    selected=0;new_zeros=0;details=[]
    for row in normalized:
        mlp=layers[row['layer']].mlp;ids=torch.tensor(row['indices'],device=mlp.up_proj.weight.device,dtype=torch.long)
        count=0;added=0
        for name,axis in (('gate_proj',0),('up_proj',0),('down_proj',1)):
            weight=getattr(mlp,name).weight
            chosen=weight.index_select(axis,ids)
            count+=chosen.numel();added+=int(chosen.count_nonzero())
            weight.index_fill_(axis,ids,0)
        selected+=count;new_zeros+=added
        details.append(dict(layer=row['layer'],original_channels=mlp.up_proj.out_features,
            zeroed_channels=len(row['indices']),selected_weight_count=count,new_zero_weight_count=added))
    after=tensor_bytes(model)
    if after!=before:raise AssertionError('Dense zero ablation must preserve registered storage')
    digest=hashlib.sha256(json.dumps(normalized,separators=(',',':')).encode()).hexdigest()
    return dict(algorithm=ALGORITHM,model_tensor_bytes=after,original_model_tensor_bytes=before,
        actual_registered_storage_saving=0.,total_model_weight_count=total_weights,total_mlp_weight_count=mlp_weights,
        selected_weight_count=selected,new_zero_weight_count=new_zeros,selected_whole_model_weight_fraction=selected/total_weights,
        selected_mlp_weight_fraction=selected/mlp_weights,new_zero_whole_model_weight_fraction=new_zeros/total_weights,
        membership_sha256=digest,layers=details,attention_modified=False,dimensions_preserved=True,
        deployed_dtype='BF16 dense tensors with exact zeros; no sparse storage or speedup claimed')

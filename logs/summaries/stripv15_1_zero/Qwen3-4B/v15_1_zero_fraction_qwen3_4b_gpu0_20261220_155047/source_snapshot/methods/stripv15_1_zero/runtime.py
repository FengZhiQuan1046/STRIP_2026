"""Set the exact source-selected Gate/Up rows and Down columns to zero."""
import hashlib,json
from fractions import Fraction
from pathlib import Path
import numpy as np
import torch
from methods.stripv11.stripv11_layers import tensor_bytes

ALGORITHM='mlp_v15_1_int2_membership_zero_ablation_v1'
FRACTION_ALGORITHM='mlp_v15_1_deu_ranked_parameter_fraction_zero_v1'

def select_parameter_fraction(model,source_memberships,score_directory,fraction):
    """Trim source-ranked memberships to the requested full-model weight fraction.

    Preserve relative layer allocation with largest remainders, then retain the
    lowest-score prefix within each original mask. Never read evaluation scores.
    """
    layers=model.model.layers;total=sum(p.numel() for p in model.parameters())
    if sorted(r['layer'] for r in source_memberships)!=list(range(len(layers))):raise ValueError('Incomplete source memberships')
    costs=[]
    for layer in layers:
        m=layer.mlp
        costs.append(m.gate_proj.in_features+m.up_proj.in_features+m.down_proj.out_features)
    if len(set(costs))!=1:raise ValueError('Parameter-fraction allocation requires equal channel costs')
    cost=costs[0];target=Fraction(str(fraction))
    if not 0<target<1:raise ValueError('Target must be in (0,1)')
    numerator=target.numerator*total;denominator=target.denominator*cost
    channels=(numerator+denominator-1)//denominator
    source=sorted(source_memberships,key=lambda r:r['layer']);counts=[len(r['indices']) for r in source];capacity=sum(counts)
    if channels>capacity:raise ValueError('Source memberships cannot supply requested parameter fraction')
    allocated=[channels*n//capacity for n in counts]
    remainders=[channels*n%capacity for n in counts]
    remaining=channels-sum(allocated)
    order=sorted(range(len(layers)),key=lambda i:(-remainders[i],i))
    for i in [i for i in order if allocated[i]<counts[i]][:remaining]:allocated[i]+=1
    if sum(allocated)!=channels:raise AssertionError('Global channel allocation mismatch')
    selected=[];artifacts=[]
    for row,count in zip(source,allocated):
        index=row['layer'];path=Path(score_directory)/f'layer_{index}.npz'
        with np.load(path,allow_pickle=False) as values:
            score=values['score'];saved_indices=values['indices']
        width=layers[index].mlp.up_proj.out_features
        if score.shape!=(width,) or not np.isfinite(score).all():raise ValueError('Invalid source scores')
        if sorted(saved_indices.tolist())!=sorted(row['indices']):raise ValueError('Source score/membership mismatch')
        ranked=np.argsort(score,kind='stable').tolist()
        if set(ranked[:len(row['indices'])])!=set(row['indices']):raise ValueError('Source mask is not the ranked prefix')
        ids=sorted(ranked[:count]);selected.append(dict(layer=index,indices=ids))
        artifacts.append(dict(layer=index,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            source_channels=len(row['indices']),zero_channels=count))
    actual=channels*cost/total
    if actual<float(target) or actual-float(target)>=cost/total:raise AssertionError('Parameter target outside one-channel tolerance')
    return selected,dict(algorithm=FRACTION_ALGORITHM,requested_model_weight_fraction=float(target),
        selected_whole_model_weight_fraction=actual,total_model_weight_count=total,weights_per_channel=cost,
        selected_channels=channels,selected_weight_count=channels*cost,rounding_tolerance_fraction=cost/total,
        rounding_policy='Round up to the next whole coupled MLP channel; error is less than one channel',
        layer_allocation='Source channel counts scaled proportionally; largest-remainder rounding',
        selection_policy='Lowest original V15.1 DEU quantization-error scores; nested subsets of source masks; no new fit or reranking',
        source_scores=artifacts)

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

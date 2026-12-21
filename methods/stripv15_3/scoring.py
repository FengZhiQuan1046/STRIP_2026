"""One additional layer-mean transform; raw V15.2 scores remain unchanged."""
from pathlib import Path
import torch
from methods.stripv15_2.scoring import decompose,teacher_statistics,layer_scores

@torch.no_grad()
def normalize_scores(raw_scores,epsilon=1e-30):
    if not raw_scores:raise ValueError('No layers to normalize')
    scores=[];means=[];flags=[]
    for i,raw in enumerate(raw_scores):
        row={k:v.clone() if torch.is_tensor(v) else v for k,v in raw.items()}
        mean={};flag={}
        for family in ('task','deu'):
            values=row[family].double()
            if values.ndim!=1 or not values.numel():raise ValueError('Expected nonempty neuron score vector')
            if not torch.isfinite(values).all() or bool((values<0).any()):raise ValueError('Negative or nonfinite raw neuron score')
            mu=float(values.mean());mean[family]=mu
            row[family+'_layer_normalized']=values/max(mu,epsilon)
            flag[family]=dict(zero=mu==0.,floor_applied=mu<epsilon)
        if row['task'].shape!=row['deu'].shape:raise ValueError('Score families have different neuron identities')
        scores.append(row);means.append(dict(layer=i,**mean));flags.append(dict(layer=i,**flag))
    totals={family:sum(float(row[family+'_layer_normalized'].sum()) for row in scores) for family in ('task','deu')}
    if totals['task']==0 and totals['deu']==0:raise ValueError('Both score families are zero')
    for row in scores:
        row['score']=sum(row[family+'_layer_normalized']/max(totals[family],epsilon) for family in ('task','deu'))
        if not torch.isfinite(row['score']).all():raise ValueError('Nonfinite normalized score')
    return scores,dict(method='per_layer_family_mean_then_global_family_sum',epsilon=epsilon,lambda_deu=1.,
        layer_means=means,layer_flags=flags,global_after_layer_normalization=totals,
        zero_task=totals['task']==0,zero_deu=totals['deu']==0)

@torch.no_grad()
def score_all(model,guide,factors,teacher,directory,score_directory,bits,emit=lambda **kw:None,raw_source=None):
    directory=Path(directory);score_directory=Path(score_directory);score_directory.mkdir(parents=True,exist_ok=True)
    raw=[]
    for i,layer in enumerate(model.model.layers):
        dest=score_directory/f'layer_{i}.pt'
        source=Path(raw_source)/f'layer_{i}.pt' if raw_source is not None else None
        if dest.exists():row=torch.load(dest,weights_only=True)
        elif source is not None and source.exists():
            row=torch.load(source,weights_only=True)
            row={k:row[k] for k in ('task','deu','base','relevance')}
            torch.save(row,dest)
        else:
            emit(event='raw_channel_scores',layer=i,bits=bits)
            row=layer_scores(layer.mlp,guide,torch.load(directory/f'layer_{i}.pt',weights_only=True),torch.load(factors[i],weights_only=True),teacher,bits)
            torch.save(row,dest)
        if len(row['task'])!=layer.mlp.up_proj.out_features:raise ValueError('Cached neuron width mismatch')
        raw.append(row)
    scores,normalizers=normalize_scores(raw)
    torch.save(dict(scores=scores,normalizers=normalizers),score_directory/'global.pt')
    emit(event='layer_mean_normalization_complete',layer_means=normalizers['layer_means'],
        global_denominators=normalizers['global_after_layer_normalization'],zero_task=normalizers['zero_task'],zero_deu=normalizers['zero_deu'])
    return scores,normalizers

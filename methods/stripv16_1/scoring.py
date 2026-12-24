"""One shared capture; refreshed rankings and actual joint-package allocation."""
import time
import numpy as np
import torch
from methods.stripv15_1.deu import channel_scores as mlp_scores
from methods.stripv16.attention import channel_scores as attention_scores
from .statistics import current_statistics, original_targets, decompose
from .allocation import remaining_order, selections, InfeasibleOptions
from .packages import LayerPackages, build_options


def cache_bytes(value, seen=None):
    seen=set() if seen is None else seen
    if torch.is_tensor(value):
        key=value.untyped_storage().data_ptr()
        if key in seen:return 0
        seen.add(key);return value.untyped_storage().nbytes()
    if isinstance(value,dict):return sum(cache_bytes(v,seen) for v in value.values())
    if isinstance(value,(list,tuple)):return sum(cache_bytes(v,seen) for v in value)
    return 0


@torch.no_grad()
def rescore(model, originals, guide, factors, masks, tables, before, saving, step,
            emit=lambda **kw:None, score_batch=8, tolerance=.005, max_refinements=1):
    start=time.perf_counter()
    with torch.enable_grad():
        statistics,metadata=current_statistics(model,guide,factors,emit)
    metadata['capture_seconds']=time.perf_counter()-start
    metadata['cached_tensor_bytes']=cache_bytes(statistics)
    device=next(model.parameters()).device
    scores=[]; orders=[]; groups=[]; rankings={}
    fixed=before-sum(int(row[f][0]) for row in tables['layers'] for f in ('mlp','qk','vo'))
    score_start=time.perf_counter()
    for i,source in enumerate(originals):
        emit(event='score_layer_start',layer=i,layers_total=len(originals))
        row=statistics[i]; mlp=source['mlp'].to(device)
        try:
            _,diagnostic=mlp_scores(mlp,dict(mlp_x=torch.cat(row['mlp']['inputs'])),
                torch.load(factors[i]['mlp'],weights_only=True),
                dict(gradients=torch.cat(row['mlp']['gradients']),relevance=row['mlp']['relevance']),bits=1)
        finally:
            mlp.cpu()
        diagnostic['relevance']=row['mlp']['relevance']
        def progress(**event):emit(layer=i,layers_total=len(originals),**event)
        attention=attention_scores(model.model.layers[i].self_attn,source['attention'],row['attn']['records'],
            torch.load(factors[i]['attn'],weights_only=True),row['attn']['relevance'],model.config,progress,batch_size=score_batch)
        layer_scores=dict(mlp=diagnostic,**attention); scores.append(layer_scores)
        order={f:remaining_order(layer_scores[f]['score'],masks[i][f]) for f in ('mlp','qk','vo')}
        orders.append(order)
        for family,value in order.items():rankings[f'layer_{i}_{family}_remaining_order']=value
        evaluator=LayerPackages(model.model.layers[i],source,masks[i],row,factors[i],model.config)
        groups.extend(build_options(evaluator,order,tables['layers'][i],i,step,score_batch,emit=emit))
        del evaluator
        emit(event='joint_layer_options_complete',layer=i,layers_total=len(originals))
    metadata['ranking_and_package_seconds']=time.perf_counter()-score_start
    solve_start=time.perf_counter()
    for refinement in range(max_refinements+1):
        try:
            chosen,selection=selections(groups,masks,fixed,before,saving,tolerance)
            break
        except InfeasibleOptions:
            if refinement==max_refinements:raise
            emit(event='refine_joint_package_grid',refinement=refinement+1)
            groups=[]
            for i,source in enumerate(originals):
                evaluator=LayerPackages(model.model.layers[i],source,masks[i],statistics[i],factors[i],model.config)
                groups.extend(build_options(evaluator,orders[i],tables['layers'][i],i,step,score_batch,
                                             refinement=refinement+1,emit=emit))
                del evaluator
    metadata['allocation_and_refinement_seconds']=time.perf_counter()-solve_start
    metadata['grid_refinements']=refinement
    metadata['peak_cuda_allocated_bytes']=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0
    metadata['normalization']=dict(method='v155_output_deu_gradient_three_term',lambda_deu=1.,mu_gradient=1.,
        selection='joint_packed_package_global_bytes',score_per_byte=False,
        qk_proxy='analytic_norm_rope_softmax_first_order',attention_cost='joint_qk_vo_with_mixed_terms_and_repacking')
    metadata['candidate_grid']=dict(initial='zero_center_twice_center_and_next_boundary',
        center='ceil(width*round_saving_increment/0.85)',refinement='quarter_center_grid_up_to_four_centers_plus_one',
        max_refinements=max_refinements)
    archive=[[{k:v for k,v in option.items() if k!='masks'} for option in group] for group in groups]
    metadata['package_options']=archive
    metadata['selected_allocation']=selection
    rankings['package_option_counts']=np.asarray([len(g) for g in groups],dtype=np.int32)
    return chosen,selection,scores,metadata,rankings

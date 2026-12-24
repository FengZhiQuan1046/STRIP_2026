"""Refresh both module types once, then score only cached local perturbations."""
import torch

from .mlp import channel_scores as mlp_scores
from .attention import channel_scores as attention_scores
from .statistics import current_statistics, original_targets, decompose


@torch.no_grad()
def rescore(model, originals, guide, factors, emit=lambda **kw: None, score_batch=8):
    with torch.enable_grad():
        statistics, metadata = current_statistics(model, guide, factors, emit)
    device = next(model.parameters()).device
    scores = []
    for i, source in enumerate(originals):
        emit(event='score_layer_start', layer=i, layers_total=len(originals))
        row = statistics[i]
        mlp = source['mlp'].to(device)
        try:
            _, diagnostic = mlp_scores(model.model.layers[i].mlp, mlp, dict(mlp_x=torch.cat(row['mlp']['inputs'])),
                                       torch.load(factors[i]['mlp'], weights_only=True),
                                       dict(relevance=row['mlp']['relevance']))
        finally:
            mlp.cpu()
        diagnostic['relevance'] = row['mlp']['relevance']
        def progress(**event):
            emit(layer=i, layers_total=len(originals), **event)
        attention = attention_scores(model.model.layers[i].self_attn, source['attention'], row['attn']['records'],
                                     torch.load(factors[i]['attn'], weights_only=True), row['attn']['relevance'],
                                     model.config, progress, batch_size=score_batch)
        attention['qk']['relevance'] = row['attn']['relevance']
        attention['vo']['relevance'] = row['attn']['relevance']
        scores.append(dict(mlp=diagnostic, **attention))
        row.clear()
        emit(event='shared_layer_scores_complete', layer=i, layers_total=len(originals))
    metadata['normalization'] = dict(method='v17_int4_to_int1_output_deu_two_term', lambda_deu=1., mu_gradient=0.,
                                     selection='within_layer_and_fixed_family', score_per_byte=False,
                                     qk_proxy='analytic_norm_rope_softmax_first_order', vo_proxy='cached_bilinear')
    return scores, metadata

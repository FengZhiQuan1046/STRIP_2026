# Embedding-cluster experiment: all-layer averages and depth curves

This is a plotting/aggregation extension of the completed token-cluster embedding-basis experiment. All 224 layer/module results are included. No model inference, clustering or training is repeated. Original per-layer figures and raw results remain unchanged.

## Figure index

| Figure | X-axis |
|---|---|
| [Cross-layer mean largest-cluster share versus SVD rank](mean_cluster_share_by_svd_rank.png) | SVD rank percentile, with an equal-layer mean |
| [Cross-layer mean positive/negative token-list purity](mean_token_purity_by_svd_rank.png) | SVD rank percentile, with an equal-layer mean |
| [Mean cluster concentration versus model layer](cluster_share_by_layer.png) | Actual zero-based model layer |
| [Raw/stable/centroid numerical controls versus layer](coordinate_controls_by_layer.png) | Actual zero-based model layer |
| [Within-layer SVD-rank continuity above shuffled reference](rank_continuity_excess_by_layer.png) | Actual zero-based model layer |
| [Middle-rank reuse of layer-specific key clusters](middle_rank_key_cluster_enrichment_by_layer.png) | Actual zero-based model layer |
| [Cross-layer mean fixed-input cluster rank curves](input_selected_cluster_mean_by_svd_rank.png) | SVD rank percentile, with an equal-layer mean |
| [Fixed-input cluster shares versus layer](input_selected_cluster_share_by_layer.png) | Actual zero-based model layer |

## Averaging and definitions

For raw expansion coefficients $c_{ki}$, the largest-cluster share is $s_i=\max_k|c_{ki}|/\sum_k|c_{ki}|$. Rank-bin means are computed separately in every layer, then averaged with equal layer weights: $\bar s_b=L^{-1}\sum_\ell |B_{\ell b}|^{-1}\sum_{i\in B_{\ell b}}s_{\ell i}$. Shaded ranges are the 10th–90th percentiles of layer-bin means, not confidence intervals.

All rank curves use twenty 5%-rank bins. Percentile 0 means the largest singular value. A direction in one layer is not aligned with a same-numbered direction in another layer; only scalar rank-profile summaries are averaged. Up/Down and different model sizes are never pooled.

Per-layer numerical-control curves show within-layer medians, explicitly named in their axes, because these are the exact saved statistics for all three coordinate families. Raw mean concentration curves are calculated from the complete per-direction CSV and are separate.

The centroid dictionary is nonorthogonal. Coefficient-square and absolute-coordinate shares are not physical projection energy. Raw/stable expansion coefficients and centroid dot products are different measurements. No all-input-token energy reference is added to a cluster-coordinate chart because it has a different definition.

The input-specific TF-IDF-selected cluster is constant over layers within a model but differs across models. Leading-rank key-cluster sets in the continuity test, by contrast, can change from layer to layer. Cluster IDs and representative tokens are not averaged across models or changing key sets.

## Completeness and strict dominance

| Model | Layers | Layer/modules | Directions | Clusters | Basis condition |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B | 36 | 72 | 184,320 | 2,560 | 1.46e+04 |
| Qwen3-8B | 36 | 72 | 294,912 | 4,096 | 6.77e+05 |
| Qwen3-14B | 40 | 80 | 409,600 | 5,120 | 7.57e+05 |

Dominance requires top absolute-coordinate share >=0.50 and top/second absolute coefficient >=2. The saved raw/stable/projection dominance counts remain zero throughout this run. This means the prespecified coordinate criterion did not pass; it does not prove the absence of interpretable features.

| Model | Module | Coordinate family | Dominant / all directions | Layers with continuity BH q < .05 |
|---|---|---|---:|---:|
| Qwen3-14B | down_proj | projection | 0 / 204800 | 0 / 40 |
| Qwen3-14B | down_proj | raw | 0 / 204800 | 0 / 40 |
| Qwen3-14B | down_proj | stable | 0 / 204800 | 0 / 40 |
| Qwen3-14B | up_proj | projection | 0 / 204800 | 0 / 40 |
| Qwen3-14B | up_proj | raw | 0 / 204800 | 0 / 40 |
| Qwen3-14B | up_proj | stable | 0 / 204800 | 0 / 40 |
| Qwen3-4B | down_proj | projection | 0 / 92160 | 0 / 36 |
| Qwen3-4B | down_proj | raw | 0 / 92160 | 0 / 36 |
| Qwen3-4B | down_proj | stable | 0 / 92160 | 0 / 36 |
| Qwen3-4B | up_proj | projection | 0 / 92160 | 0 / 36 |
| Qwen3-4B | up_proj | raw | 0 / 92160 | 0 / 36 |
| Qwen3-4B | up_proj | stable | 0 / 92160 | 0 / 36 |
| Qwen3-8B | down_proj | projection | 0 / 147456 | 0 / 36 |
| Qwen3-8B | down_proj | raw | 0 / 147456 | 0 / 36 |
| Qwen3-8B | down_proj | stable | 0 / 147456 | 0 / 36 |
| Qwen3-8B | up_proj | projection | 0 / 147456 | 0 / 36 |
| Qwen3-8B | up_proj | raw | 0 / 147456 | 0 / 36 |
| Qwen3-8B | up_proj | stable | 0 / 147456 | 0 / 36 |

## Figures

### Cross-layer mean largest-cluster share versus SVD rank

![Cross-layer mean largest-cluster share versus SVD rank](mean_cluster_share_by_svd_rank.png)

### Cross-layer mean positive/negative token-list purity

![Cross-layer mean positive/negative token-list purity](mean_token_purity_by_svd_rank.png)

### Mean cluster concentration versus model layer

![Mean cluster concentration versus model layer](cluster_share_by_layer.png)

### Raw/stable/centroid numerical controls versus layer

![Raw/stable/centroid numerical controls versus layer](coordinate_controls_by_layer.png)

### Within-layer SVD-rank continuity above shuffled reference

![Within-layer SVD-rank continuity above shuffled reference](rank_continuity_excess_by_layer.png)

### Middle-rank reuse of layer-specific key clusters

![Middle-rank reuse of layer-specific key clusters](middle_rank_key_cluster_enrichment_by_layer.png)

### Cross-layer mean fixed-input cluster rank curves

![Cross-layer mean fixed-input cluster rank curves](input_selected_cluster_mean_by_svd_rank.png)

### Fixed-input cluster shares versus layer

![Fixed-input cluster shares versus layer](input_selected_cluster_share_by_layer.png)

## Exported data

Per-layer/rank-bin means (local archive), [cross-layer rank means and variation](cross_layer_rank_means.csv), [per-layer rank-range means](per_layer_rank_stratum_means.csv), [cross-layer summary](cross_layer_summary.csv), [numerical/continuity controls](per_layer_controls.csv), [fixed-input cluster per layer](input_selected_cluster_per_layer.csv), [provenance](provenance.json).

The source experiment is `preliminary/results/20261208_225657_token_cluster_basis_v1`. Full exact original SVD/cluster data remain in central ignored NPZ storage. The new plots use only saved CSV/JSON scalars and full per-direction CSV rows, avoiding new large arrays. No causal pruning, task-generalization or interpretability advantage is inferred from these descriptive averages.

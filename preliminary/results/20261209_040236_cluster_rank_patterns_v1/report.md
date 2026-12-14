# Cluster-level proportions versus DEU score rank

## Current status

`{'state': 'complete'}`
Completed plot groups: **8,064**. [Metric catalog](metric_catalog.md).

## What is being tested

Search for positive associations between DEU scoring and cluster concentration, token-list purity/alignment, fixed-input cluster mass, lexical rarity, numerical stability and cross-layer anchor reuse. This is a broad exploratory scan, not a claim that any high-scoring direction is more interpretable. Scores and cluster metrics are kept separate.

## Rankings and safeguards

- Static singular-value rank is distinct from task/input-dependent contribution rank. Cached scores include absolute/signed gradient-margin proxies, detector RMS, eight task means and eight representative cached inputs. The old cached Gram-SVD scores match native components by singular rank; spectrum mismatch and nearly degenerate gaps are recorded. Their gradients/positions differ from original direct-logit SCA.
- A new forward/backward pass uses the exact fixed brain-protection ARC input. Native saved singular vectors project its actual activations and margin gradients, avoiding cached-basis alignment. Record final-token and all-position first-order gradient contributions, detector/effector factors and (Down only) target-LM-head direct-logit SCA. These are sensitivity/readout scores, not measured ablation effects. Original clean accuracy and the full case are in each model's capture_complete.json.
- Input TF-IDF metrics refer to the existing fixed ARC query, even when a sorting order refers to another task/input. That pairing is explicitly a cross-context association, not proof of importance for the ordering input.
- Each metric is computed without multiplying by the sorting score. The final black-panel sorting-score control is tautological and excluded from candidate findings. Coefficient-square shares in an oblique basis are not physical explained energy. Orthogonal-control axes are mixtures, not pure clusters.
- All proportion-like curves show rank-bin mean divided by the overall metric mean: 1 is average, above 1 is enrichment. Raw bin means, top/bottom decile values, top 1/5/10/25% enrichment and total metric shares, middle-band values and Spearman rho are retained. Constant metrics are not evidence; no-variation statistics get p=1.
- Permute 20 whole rank blocks 199 times, preserving within-block structure. P values are one-sided permutation diagnostics for positive Spearman association; BH correction is only across metrics in the SAME plot group, not across this entire search. Block exchangeability and layer dependence limit formal inference.
- Leading-score anchor clusters are selected from even layers only. Odd layers are reserved for replication; discovery and confirmation roles are stored in every group. Shared cluster bases and correlated network layers are not independent experimental replicates. Cross-model consistency and stable/projection/seed controls are required before treating a trend as a useful candidate.
- The predefined catalog covers 175 metrics (including diagnostics/constant thresholds, not 175 independent claims). Every completed model/layer/module/order group immediately saves rank_curves.png, a self-contained all_metrics.html selector for all 175 metrics, definitions, all metric statistics and exact bin values. Raw per-direction metric/score arrays are centrally stored under ignored npz_artifacts. No language-model training occurs. The report and figure index update after each module.

## Model progress

| Model | Completed score-order plots | Completed layer/module blocks |
|---|---:|---:|
| Qwen3-4B | 2592 | 72 |
| Qwen3-8B | 2592 | 72 |
| Qwen3-14B | 2880 | 80 |

## Cross-model comparison

Across 12,600 matched combinations of projection, ranking and metric, none exceeded a median Spearman correlation of 0.10 on even layers in all three models. The strongest minimum correlation was 0.0791 for Down projection singular-value ranking and the orthogonal coefficient norm. Its minimum on held-out odd layers was 0.0679.

![Cross-model rank comparison](cross_model_overview.png)

[Top ten combinations](cross_model_top10.csv). The full scan remains in the local archive. These associations do not establish that a direction can be pruned safely.

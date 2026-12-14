# Input-token projection with the explicit singular-value factor removed

Run status: `{'state': 'complete', 'version': 'explicit_sigma_factor_v1'}`. Completed layer/module/source groups: 300.

## What is and is not removed

The original projection already used unit singular vectors without singular-value multiplication. Its energy values are reused exactly. Dividing those energy values by sigma squared would introduce inverse weighting rather than remove an existing factor. This experiment instead removes the explicit sigma factor in the INPUT-DEPENDENT RANKING SCORE.

For $W=\sum_i\sigma_i u_i v_i^T$, fixed native module input $h_t$ and output gradient $g_t$, the first-order component score is
$$c_i=\sigma_i\sum_t (u_i^Tg_t)(v_i^Th_t),\qquad r_i^{\mathrm{original}}=|c_i|,\qquad r_i^{\mathrm{neutral}}=|c_i|/\sigma_i.$$

For Down direct-logit SCA, replace the gradient with the target-token LM-head vector and use the last prompt position. Up uses the cached input-side V basis; Down uses the output-side U basis. The cached factors contain one explicit sigma, which is removed once, not twice.

The plotted token energy remains $E_i(x)=\sum_t w_t(\hat e_t^Tq_i)^2$, with $\sum_iE_i\approx1$. Only the ranking changes between the original and neutral comparison panels.

**Scope:** this is a conditional local first-order equal-singular-value diagnostic at fixed original-model activations/gradients. It is not a forward/backward pass through a spectrally flattened network. Native activations, gradients, singular-vector geometry and correlations with sigma can retain indirect dependence. Neutral ranks need not be statistically independent of singular values. Partial Spearman correlations controlling singular-value rank are provided as a descriptive sensitivity analysis, not causal adjustment.

## Protocol and outputs

- Qwen3-4B, 8B and official 14B (the prior proxy for requested 13B), all layers, Up and Down. Run on physical GPU1 in a separate tmux session. No clustering or retraining. Reuse the existing exact-basis raw arrays and gradient capture.
- Identical fixed ARC brain-protection input and original TF-IDF keyword selection; full input metadata is copied per model. This rerun isolates score normalization for that input; it does not newly collect per-input gradients for all 128 prompts.
- Input embeddings are primary for both modules; untied LM-head vectors are a separate Down sensitivity control. The original matrices and SVD axes remain unchanged.
- Scores are divided by sigma in float64 after exact-basis native score calculation. Require sigma / max(sigma) > 1e-6 for every main direction, otherwise stop rather than silently clamp. Additional cutoffs 1e-4, 1e-3 and 1e-2 are reported separately.
- `*_ranking_ablation.png`: original versus neutral ordering, identical energy values, with input/vocabulary enrichment below. `coefficient_weighting_control.png`: original unit-direction projection versus deliberately sigma-squared-weighted projection, both on singular-value rank. Dashed weighted curves are artificial diagnostics, not the original measurement.
- Each neutral ranking directory contains the detailed six-panel plot, individual keyword curves, binned CSV and per-metric statistics. Small score/order arrays are saved centrally in ignored NPZ storage; large raw projections are referenced through provenance rather than duplicated.
- Spearman rho, head/tail ratios, score/sigma associations and partial rank correlations are descriptive. Permutation p-values and within-group BH follow the previous implementation; comparisons across layers/models are not independent and do not establish pruning safety.

## Live comparisons

### Qwen3-4B

Completed groups: 72.

[Across-layer comparison](Qwen3-4B/ranking_ablation_overview.png)

- up_proj, original: median keyword-enrichment rho **0.0103**; positive in **24/36** completed layers.
- up_proj, sigma_neutral: median keyword-enrichment rho **-0.0029**; positive in **15/36** completed layers.
- down_proj, original: median keyword-enrichment rho **0.0042**; positive in **24/36** completed layers.
- down_proj, sigma_neutral: median keyword-enrichment rho **-0.0034**; positive in **16/36** completed layers.


### Qwen3-8B

Completed groups: 108.

[Across-layer comparison](Qwen3-8B/ranking_ablation_overview.png)

- up_proj, original: median keyword-enrichment rho **0.0022**; positive in **21/36** completed layers.
- up_proj, sigma_neutral: median keyword-enrichment rho **0.0006**; positive in **18/36** completed layers.
- down_proj, original: median keyword-enrichment rho **-0.0016**; positive in **17/36** completed layers.
- down_proj, sigma_neutral: median keyword-enrichment rho **0.0025**; positive in **19/36** completed layers.


### Qwen3-14B

Completed groups: 120.

[Across-layer comparison](Qwen3-14B/ranking_ablation_overview.png)

- up_proj, original: median keyword-enrichment rho **-0.0018**; positive in **16/40** completed layers.
- up_proj, sigma_neutral: median keyword-enrichment rho **-0.0020**; positive in **18/40** completed layers.
- down_proj, original: median keyword-enrichment rho **0.0044**; positive in **25/40** completed layers.
- down_proj, sigma_neutral: median keyword-enrichment rho **0.0041**; positive in **25/40** completed layers.


Positive rho means high ranking scores align with larger token energy or enrichment; near-zero or negative results are retained. Removing the explicit factor alone does not require a decreasing curve. All statistics (local archive) and [cross-layer summaries](cross_layer_summary.csv).

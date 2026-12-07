# Qwen3 adjacent-layer DEU pruning

For each pair of adjacent MLP down projections, upstream DEUs are sampled in strata based on singular-value rank and calibration activation energy. Each intervention removes one rank-one DEU contribution and records the before and after scores of all downstream DEUs for each prompt. The score is `σⱼ(vⱼᵀz)(uⱼᵀeₜ)`. A positive change means a larger direct contribution to the fixed target token.

The layer sweep intervenes on the last prompt position. The four-condition analysis tests last-position and all-position interventions separately. The interaction is the margin cost of removing the downstream DEU with upstream pruning minus that cost with the upstream DEU retained. A positive value means downstream removal becomes more costly after upstream removal.

The search removes four of 12 calibration-selected DEUs and compares one-shot ranking, recomputed greedy selection, and exhaustive search over 495 masks. Masks are selected using calibration KL and evaluated on independent held-out prompts. This subject–verb agreement pilot splits prompts by contrast group.

Red indicates a score increase and blue indicates a decrease. The panels show early, middle, and late layers. Each column groups adjacent downstream ranks and shows the signed value with the largest absolute change in that bin. The NPZ files retain the full per-layer measurements.

| Model | Method | Calibration KL ↓ | Held-out KL ↓ | Held-out margin ↑ | Held-out accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | full | 0 | 0 | 3.8438 | 100.0% |
| Qwen3-4B | one_shot | 0.00151573 | 0.0036863 | 3.8711 | 100.0% |
| Qwen3-4B | recomputed_greedy | 0.00151573 | 0.0036863 | 3.8711 | 100.0% |
| Qwen3-4B | exhaustive | 0.00151573 | 0.0036863 | 3.8711 | 100.0% |
| Qwen3-8B | full | 0 | 0 | 3.9375 | 100.0% |
| Qwen3-8B | one_shot | 0.00115307 | 0.00196065 | 3.8984 | 100.0% |
| Qwen3-8B | recomputed_greedy | 0.00115307 | 0.00196065 | 3.8984 | 100.0% |
| Qwen3-8B | exhaustive | 0.00115307 | 0.00196065 | 3.8984 | 100.0% |
| Qwen3-14B | full | 0 | 0 | 3.6016 | 100.0% |
| Qwen3-14B | one_shot | 0.000624069 | 0.00124777 | 3.5566 | 100.0% |
| Qwen3-14B | recomputed_greedy | 0.000579618 | 0.000761478 | 3.6152 | 100.0% |
| Qwen3-14B | exhaustive | 0.000576147 | 0.00191855 | 3.5859 | 100.0% |

## Qwen3-4B

[Layerwise changes and four-condition interactions](Qwen3-4B/overview.png) · [Signed score-change heatmap](Qwen3-4B/signed_changes.png) · [Pruning strategy comparison](Qwen3-4B/strategy.png)

![Qwen3-4B Pruning strategies](Qwen3-4B/strategy.png)

[Layerwise candidates and controls (CSV)](Qwen3-4B/interactions.csv) · [Masks and comparison metrics](Qwen3-4B/search.json) · [Raw data schema](Qwen3-4B/metadata.json)

Each intervention removes one upstream DEU and measures the change in downstream concentration (ΔHHI). The across-DEU plot fixes the prompt and measures how strongly scores concentrate in a few downstream DEUs. The across-prompt plot fixes a downstream DEU and measures concentration across held-out prompts. Red indicates greater concentration and blue indicates greater dispersion. Effector ΔHHI is zero because the basis and LM head are fixed.

[Change in concentration across downstream DEUs](Qwen3-4B/concentration_across_deus.png) · [Change in across-prompt concentration per downstream DEU](Qwen3-4B/concentration_across_prompts.png) · [Concentration data schema](Qwen3-4B/concentration/metadata.json)

These plots use the same upstream interventions and color scale, with downstream DEUs reordered by calibration scores. The first three rank by mean absolute scores. Joint concentration normalizes `|detector × effector|` across prompts and computes HHI on a 0–1 scale. Higher values indicate that fewer prompts account for more of the contribution. Each cell shows the mean signed held-out score change with the largest magnitude in its rank bin.

[Detector ranking](Qwen3-4B/signed_changes_detector.png) · [Effector ranking](Qwen3-4B/signed_changes_effector.png) · [Detector × effector ranking](Qwen3-4B/signed_changes_joint.png) · [Joint concentration ranking](Qwen3-4B/signed_changes_joint_concentration.png)

Scores, DEU IDs, and zero-based ranks are stored per model in `signed_changes_ranking_XX_YY.csv`.

The three strategies select 1 distinct pruning masks. The median absolute held-out four-condition interaction is 0.0195 for candidates selected by the largest calibration score change and 0.0234 for controls with the same source and a randomly chosen target in the same rank band.

The examples below are the largest positive and negative mean score changes selected on the calibration set. DEU and layer IDs start at zero. The interaction uses final logit margins under all-position ablation.

| Upstream → downstream layer | DEU IDs | Calibration score change | Held-out score change | Held-out interaction |
| --- | --- | ---: | ---: | ---: |
| 34 → 35 | 48 → 3 | +0.0221 | +0.0138 | -0.0078 |
| 34 → 35 | 48 → 1 | -0.0538 | -0.0711 | +0.0254 |

## Qwen3-8B

[Layerwise changes and four-condition interactions](Qwen3-8B/overview.png) · [Signed score-change heatmap](Qwen3-8B/signed_changes.png) · [Pruning strategy comparison](Qwen3-8B/strategy.png)

![Qwen3-8B Pruning strategies](Qwen3-8B/strategy.png)

[Layerwise candidates and controls (CSV)](Qwen3-8B/interactions.csv) · [Masks and comparison metrics](Qwen3-8B/search.json) · [Raw data schema](Qwen3-8B/metadata.json)

Each intervention removes one upstream DEU and measures the change in downstream concentration (ΔHHI). The across-DEU plot fixes the prompt and measures how strongly scores concentrate in a few downstream DEUs. The across-prompt plot fixes a downstream DEU and measures concentration across held-out prompts. Red indicates greater concentration and blue indicates greater dispersion. Effector ΔHHI is zero because the basis and LM head are fixed.

[Change in concentration across downstream DEUs](Qwen3-8B/concentration_across_deus.png) · [Change in across-prompt concentration per downstream DEU](Qwen3-8B/concentration_across_prompts.png) · [Concentration data schema](Qwen3-8B/concentration/metadata.json)

These plots use the same upstream interventions and color scale, with downstream DEUs reordered by calibration scores. The first three rank by mean absolute scores. Joint concentration normalizes `|detector × effector|` across prompts and computes HHI on a 0–1 scale. Higher values indicate that fewer prompts account for more of the contribution. Each cell shows the mean signed held-out score change with the largest magnitude in its rank bin.

[Detector ranking](Qwen3-8B/signed_changes_detector.png) · [Effector ranking](Qwen3-8B/signed_changes_effector.png) · [Detector × effector ranking](Qwen3-8B/signed_changes_joint.png) · [Joint concentration ranking](Qwen3-8B/signed_changes_joint_concentration.png)

Scores, DEU IDs, and zero-based ranks are stored per model in `signed_changes_ranking_XX_YY.csv`.

The three strategies select 1 distinct pruning masks. The median absolute held-out four-condition interaction is 0.0234 for candidates selected by the largest calibration score change and 0.0312 for controls with the same source and a randomly chosen target in the same rank band.

The examples below are the largest positive and negative mean score changes selected on the calibration set. DEU and layer IDs start at zero. The interaction uses final logit margins under all-position ablation.

| Upstream → downstream layer | DEU IDs | Calibration score change | Held-out score change | Held-out interaction |
| --- | --- | ---: | ---: | ---: |
| 34 → 35 | 2635 → 1 | +0.0334 | +0.0415 | -0.0137 |
| 34 → 35 | 1617 → 1 | -0.0576 | -0.0354 | +0.0176 |

## Qwen3-14B

[Layerwise changes and four-condition interactions](Qwen3-14B/overview.png) · [Signed score-change heatmap](Qwen3-14B/signed_changes.png) · [Pruning strategy comparison](Qwen3-14B/strategy.png)

![Qwen3-14B Pruning strategies](Qwen3-14B/strategy.png)

[Layerwise candidates and controls (CSV)](Qwen3-14B/interactions.csv) · [Masks and comparison metrics](Qwen3-14B/search.json) · [Raw data schema](Qwen3-14B/metadata.json)

Each intervention removes one upstream DEU and measures the change in downstream concentration (ΔHHI). The across-DEU plot fixes the prompt and measures how strongly scores concentrate in a few downstream DEUs. The across-prompt plot fixes a downstream DEU and measures concentration across held-out prompts. Red indicates greater concentration and blue indicates greater dispersion. Effector ΔHHI is zero because the basis and LM head are fixed.

[Change in concentration across downstream DEUs](Qwen3-14B/concentration_across_deus.png) · [Change in across-prompt concentration per downstream DEU](Qwen3-14B/concentration_across_prompts.png) · [Concentration data schema](Qwen3-14B/concentration/metadata.json)

These plots use the same upstream interventions and color scale, with downstream DEUs reordered by calibration scores. The first three rank by mean absolute scores. Joint concentration normalizes `|detector × effector|` across prompts and computes HHI on a 0–1 scale. Higher values indicate that fewer prompts account for more of the contribution. Each cell shows the mean signed held-out score change with the largest magnitude in its rank bin.

[Detector ranking](Qwen3-14B/signed_changes_detector.png) · [Effector ranking](Qwen3-14B/signed_changes_effector.png) · [Detector × effector ranking](Qwen3-14B/signed_changes_joint.png) · [Joint concentration ranking](Qwen3-14B/signed_changes_joint_concentration.png)

Scores, DEU IDs, and zero-based ranks are stored per model in `signed_changes_ranking_XX_YY.csv`.

The three strategies select 3 distinct pruning masks. The median absolute held-out four-condition interaction is 0.0137 for candidates selected by the largest calibration score change and 0.0195 for controls with the same source and a randomly chosen target in the same rank band.

The examples below are the largest positive and negative mean score changes selected on the calibration set. DEU and layer IDs start at zero. The interaction uses final logit margins under all-position ablation.

| Upstream → downstream layer | DEU IDs | Calibration score change | Held-out score change | Held-out interaction |
| --- | --- | ---: | ---: | ---: |
| 38 → 39 | 1758 → 2 | +0.0833 | +0.0579 | +0.0117 |
| 38 → 39 | 867 → 2 | -0.0794 | -0.1267 | +0.0034 |

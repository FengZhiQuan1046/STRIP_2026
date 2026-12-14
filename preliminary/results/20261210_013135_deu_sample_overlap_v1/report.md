# High-score DEU overlap across different inputs of the same dataset

## Scope and score

All three Qwen3 models are targeted: 4B, 8B and official 14B (the existing requested-13B proxy), all Up/Down layers. Each of eight reasoning datasets contributes twelve prior calibration inputs, so every dataset/layer/module has 66 different-input pairs. No new model inference, training or clustering is performed. GPU1 computes set intersections in a new tmux run.

The source is 20261207_033628_reasoning_deu_circuits_up_down screen arrays. All samples in one module share the SAME cached Gram-SVD basis, so no matching to a different/native SVD basis is attempted. These caches use the mean of (context-mean detector times context-mean gradient-effector) and (final-position detector times final-position gradient-effector). This is not the sum over all token positions of individual products used in the newer single-input native capture.

$$c_i(x)=\tfrac12[d_i^{\mathrm{ctx}}(x)e_i^{\mathrm{ctx}}(x)+d_i^{\mathrm{last}}(x)e_i^{\mathrm{last}}(x)],\quad s_i^{\mathrm{original}}=|c_i|,\quad s_i^{\mathrm{neutral}}=|c_i|/\sigma_i.$$

Primary mode sigma_neutral follows the recent explicit-factor-removal diagnostic; original is a sensitivity control. The objective is the correct-option margin, so ranks depend on both the input and its labeled correct answer. Large negative and positive contributions both count as high score after taking the absolute value.

$$S_k(x)=\operatorname{TopK}_i s_i(x),\quad O(x,y)=\frac{|S_k(x)\cap S_k(y)|}{k},\quad J(x,y)=\frac{|S_k(x)\cap S_k(y)|}{2k-|S_k(x)\cap S_k(y)|}.$$

The random-set expectation is $\mathbb E[O]=k/D$. Chance-corrected overlap is $(O-k/D)/(1-k/D)$. The exact random Jaccard expectation is computed under the hypergeometric intersection distribution, not assumed equal to $k/D$.

## Safeguards

- Top fractions are 1%, 2%, 5%, 10% and 20%; k is their ceiling times the eligible module rank D. Main figures show 5%.
- Exclude directions with sigma/max(sigma) <=1e-6 in both modes. Save the eligible IDs and excluded count; normalize over the same universe for both score definitions.
- Break exact boundary ties by independent deterministic input-specific permutations before stable sorting. All-zero-score samples are unsupported rather than given artificially identical sets.
- Compare IDs only within the same model/layer/projection. The same integer rank in two modules is not treated as the same DEU.
- Within-dataset statistics exclude self-pairs. Between-dataset references include all cross-input pairs. Layer means receive equal weight.
- Same-versus-different correct-answer-label overlap is saved as a diagnostic. It does not fully remove answer/format confounds. No pairwise independent-sample significance claim is made.
- All inputs are the prior calibration split, not new held-out evaluation samples. High overlap is not proof of task-specific semantics, causal necessity, graph sufficiency or safe pruning.

## Figures

| Mode | Dataset/model overview | Within versus between datasets | Layer trajectories | Top-fraction sensitivity |
|---|---|---|---|---|
| sigma_neutral | [overview](sigma_neutral/same_dataset_overlap_overview.png) | [comparison](sigma_neutral/within_vs_between_datasets.png) | [layers](sigma_neutral/overlap_by_layer.png) | [thresholds](sigma_neutral/overlap_vs_top_fraction.png) |
| original | [overview](original/same_dataset_overlap_overview.png) | [comparison](original/within_vs_between_datasets.png) | [layers](original/overlap_by_layer.png) | [thresholds](original/overlap_vs_top_fraction.png) |

## Completed model sample-pair figures

- Qwen3-4B: [sigma-neutral sample pairs](Qwen3-4B/sigma_neutral/sample_pair_overlap_top05.png), [original-score sample pairs](Qwen3-4B/original/sample_pair_overlap_top05.png). Exact examples are in Qwen3-4B/samples.json (local archive).
- Qwen3-8B: [sigma-neutral sample pairs](Qwen3-8B/sigma_neutral/sample_pair_overlap_top05.png), [original-score sample pairs](Qwen3-8B/original/sample_pair_overlap_top05.png). Exact examples are in Qwen3-8B/samples.json (local archive).
- Qwen3-14B: [sigma-neutral sample pairs](Qwen3-14B/sigma_neutral/sample_pair_overlap_top05.png), [original-score sample pairs](Qwen3-14B/original/sample_pair_overlap_top05.png). Exact examples are in Qwen3-14B/samples.json (local archive).

## Primary top-5% summaries

| Model | Module | Dataset | Layers | Same-dataset overlap | Different-dataset overlap | Difference (pp) |
|---|---|---|---:|---:|---:|---:|
| Qwen3-14B | down_proj | arcc | 40 | 21.92% | 16.80% | +5.12 |
| Qwen3-14B | down_proj | arce | 40 | 22.87% | 16.58% | +6.29 |
| Qwen3-14B | down_proj | boolq | 40 | 22.29% | 10.44% | +11.85 |
| Qwen3-14B | down_proj | hellaswag | 40 | 20.05% | 15.22% | +4.83 |
| Qwen3-14B | down_proj | obqa | 40 | 25.09% | 17.48% | +7.61 |
| Qwen3-14B | down_proj | piqa | 40 | 24.15% | 16.29% | +7.86 |
| Qwen3-14B | down_proj | siqa | 40 | 25.53% | 17.22% | +8.30 |
| Qwen3-14B | down_proj | winogrande | 40 | 26.72% | 16.66% | +10.06 |
| Qwen3-14B | up_proj | arcc | 40 | 25.13% | 20.88% | +4.26 |
| Qwen3-14B | up_proj | arce | 40 | 26.05% | 20.79% | +5.26 |
| Qwen3-14B | up_proj | boolq | 40 | 25.41% | 15.31% | +10.10 |
| Qwen3-14B | up_proj | hellaswag | 40 | 23.86% | 19.63% | +4.22 |
| Qwen3-14B | up_proj | obqa | 40 | 28.35% | 21.71% | +6.63 |
| Qwen3-14B | up_proj | piqa | 40 | 27.58% | 20.70% | +6.87 |
| Qwen3-14B | up_proj | siqa | 40 | 29.29% | 21.70% | +7.59 |
| Qwen3-14B | up_proj | winogrande | 40 | 29.48% | 20.93% | +8.54 |
| Qwen3-4B | down_proj | arcc | 36 | 23.91% | 18.53% | +5.38 |
| Qwen3-4B | down_proj | arce | 36 | 25.03% | 18.16% | +6.88 |
| Qwen3-4B | down_proj | boolq | 36 | 27.13% | 11.45% | +15.68 |
| Qwen3-4B | down_proj | hellaswag | 36 | 19.71% | 16.90% | +2.81 |
| Qwen3-4B | down_proj | obqa | 36 | 26.13% | 18.94% | +7.20 |
| Qwen3-4B | down_proj | piqa | 36 | 27.43% | 18.27% | +9.16 |
| Qwen3-4B | down_proj | siqa | 36 | 25.63% | 18.18% | +7.45 |
| Qwen3-4B | down_proj | winogrande | 36 | 31.45% | 18.45% | +13.00 |
| Qwen3-4B | up_proj | arcc | 36 | 27.67% | 22.87% | +4.80 |
| Qwen3-4B | up_proj | arce | 36 | 28.18% | 22.59% | +5.59 |
| Qwen3-4B | up_proj | boolq | 36 | 29.30% | 16.83% | +12.47 |
| Qwen3-4B | up_proj | hellaswag | 36 | 24.75% | 21.85% | +2.89 |
| Qwen3-4B | up_proj | obqa | 36 | 29.26% | 23.31% | +5.95 |
| Qwen3-4B | up_proj | piqa | 36 | 30.59% | 22.93% | +7.66 |
| Qwen3-4B | up_proj | siqa | 36 | 28.80% | 22.59% | +6.21 |
| Qwen3-4B | up_proj | winogrande | 36 | 34.48% | 22.97% | +11.51 |
| Qwen3-8B | down_proj | arcc | 36 | 20.12% | 16.84% | +3.28 |
| Qwen3-8B | down_proj | arce | 36 | 22.05% | 16.69% | +5.36 |
| Qwen3-8B | down_proj | boolq | 36 | 30.37% | 10.36% | +20.01 |
| Qwen3-8B | down_proj | hellaswag | 36 | 19.66% | 15.89% | +3.76 |
| Qwen3-8B | down_proj | obqa | 36 | 23.99% | 17.48% | +6.51 |
| Qwen3-8B | down_proj | piqa | 36 | 22.68% | 16.56% | +6.12 |
| Qwen3-8B | down_proj | siqa | 36 | 24.39% | 17.49% | +6.89 |
| Qwen3-8B | down_proj | winogrande | 36 | 27.70% | 17.37% | +10.33 |
| Qwen3-8B | up_proj | arcc | 36 | 23.95% | 20.83% | +3.12 |
| Qwen3-8B | up_proj | arce | 36 | 25.41% | 20.72% | +4.69 |
| Qwen3-8B | up_proj | boolq | 36 | 31.30% | 14.62% | +16.68 |
| Qwen3-8B | up_proj | hellaswag | 36 | 23.75% | 20.06% | +3.70 |
| Qwen3-8B | up_proj | obqa | 36 | 27.04% | 21.20% | +5.84 |
| Qwen3-8B | up_proj | piqa | 36 | 25.58% | 20.63% | +4.96 |
| Qwen3-8B | up_proj | siqa | 36 | 27.59% | 21.31% | +6.27 |
| Qwen3-8B | up_proj | winogrande | 36 | 29.90% | 21.10% | +8.80 |

All layer/dataset statistics (local archive), [aggregated summaries](dataset_overlap_summary.csv). Per-module top-k IDs and exact intersection counts are stored under centrally ignored npz_artifacts. CSV, JSON, figures and this report remain outside the ignored array directory. Exact source files and score definitions are saved per module.

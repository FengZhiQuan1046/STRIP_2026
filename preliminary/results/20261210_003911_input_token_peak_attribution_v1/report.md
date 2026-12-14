# Exact token sources of the all-input projection peak

![Leading-bin excess attribution](leading_bin_token_attribution.png)

![Excluding peak-driver terms from the average](peak_token_exclusion_overview.png)

## What is being explained

This analyzes the same fixed ARC brain-protection input, sigma-neutral native-gradient ranking, input-embedding source and all Up/Down layers. We identify exact token IDs rather than infer their role from word categories. Three models are Qwen3-4B, 8B and official 14B (the prior proxy for requested 13B).

For token ID $j$ with occurrence count $n_j$ in $N$ valid input positions, define $e_{j,b}=\sum_{i\in B_b}(\hat e_j^Tq_i)^2$. Then
$$E_b^{\rm input}=\sum_j\frac{n_j}{N}e_{j,b},\quad C_{j,b}=\frac{n_j}{N}e_{j,b},\quad\Delta_{j,b}=\frac{n_j}{N}(e_{j,b}-E_b^{\rm vocab}).$$

$$\sum_j C_{j,b}=E_b^{\rm input},\qquad\sum_j\Delta_{j,b}=E_b^{\rm input}-E_b^{\rm vocab}.$$

Raw C measures who occupies the leading bin; signed Delta measures who creates excess over the whole-vocabulary reference. We save both, plus excess over the actual bin direction fraction (not an approximate 0.05). All plots keep the original DEU ranking fixed and use equal layer weights. Positive-excess shares divide by the sum of positive contributions, not the net excess, so cancellation cannot create misleading shares above 100%.

## Main peak drivers

| Model | Module | Layers | Original first-bin energy | Vocabulary | Largest excess token | Top two IDs | Top-two share of positive excess | First-bin energy excluding top two IDs |
|---|---|---:|---:|---:|---|---|---:|---:|
| Qwen3-4B | up_proj | 36 | 5.80% | 5.29% | `[NL]` x4 | `[NL] + :` | 63.6% | 5.45% |
| Qwen3-4B | down_proj | 36 | 5.81% | 5.34% | `[NL]` x4 | `[NL] + :` | 63.6% | 5.45% |
| Qwen3-8B | up_proj | 36 | 7.31% | 5.02% | `:` x5 | `: + [SP]the` | 62.7% | 6.19% |
| Qwen3-8B | down_proj | 36 | 5.92% | 5.01% | `[SP]the` x5 | `[SP]the + :` | 59.6% | 5.50% |
| Qwen3-14B | up_proj | 40 | 6.22% | 5.02% | `[NL]` x4 | `[NL] + :` | 69.1% | 5.51% |
| Qwen3-14B | down_proj | 40 | 5.87% | 5.03% | `[NL]` x4 | `[NL] + :` | 65.8% | 5.40% |

Read [NL] as a newline and [SP] as a literal space. Exact token strings, IDs, counts and positions are saved per model. Exclusions re-average all remaining input positions; the vocabulary reference remains unchanged.

## Figures and raw records

- [Excess-energy attribution](leading_bin_token_attribution.png): exact leading-peak drivers, including negative contributions in the remainder.
- [Raw leading-bin composition](leading_bin_raw_energy_composition.png): occurrence-weighted total contributions.
- [Token-exclusion diagnostic](peak_token_exclusion_overview.png): original average versus excluding the one/two/three largest excess IDs from that average.
- [Every actual input position](input_position_rank_heatmap.png): decoded token-by-rank heatmaps with a common color scale.
- [Peak-driver summaries](peak_driver_summary.csv), [all mean token contributions](mean_head_token_contributions.csv), [all mean rank curves](mean_token_rank_contributions.csv).

## Top-three residual check

| Model | Module | Three largest excess IDs | Share of positive excess | First-bin energy after excluding all three IDs |
|---|---|---|---:|---:|
| Qwen3-4B | up_proj | `[NL] + : + [SP]the` | 90.8% | 5.22% |
| Qwen3-4B | down_proj | `[NL] + : + [SP]the` | 86.7% | 5.25% |
| Qwen3-8B | up_proj | `: + [SP]the + [NL]` | 93.1% | 5.26% |
| Qwen3-8B | down_proj | `[SP]the + : + [NL]` | 88.9% | 5.15% |
| Qwen3-14B | up_proj | `[NL] + : + [SP]the` | 85.3% | 5.30% |
| Qwen3-14B | down_proj | `[NL] + : + [SP]the` | 85.9% | 5.21% |

## Validation and limits

Every unique-token energy vector is checked to sum to one within 1e-3. The count-weighted curves reconstruct the original saved all-token curves to absolute error below 1e-6, and excess contributions reconstruct the input-vocabulary difference. Per-layer CSVs preserve signed and raw contributions for every observed token ID in every rank bin. Compact bin arrays are saved centrally via npz_storage; existing full projections are referenced, not duplicated.

The exclusion diagnostic removes terms from a static average, not tokens from an LLM input. It does not rerun the model, recompute activations/gradients/ranks, or test answer changes. This is exact accounting of a plotted statistic, not proof of a causal mechanism or pruning safety. The result applies to the fixed prompt; effects of its formatting require separate counterfactual prompt experiments.

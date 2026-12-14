# Broad trends in completed input-token projection experiments

All three models are complete: 36 layers for Qwen3-4B and 8B, 40 for Qwen3-14B; both Up and Down. The conclusions below primarily concern the input-embedding source and the sigma-neutral native-gradient ranking for the same fixed ARC input.

![All-token versus keyword overview](sigma_neutral_all_token_overview.png)

## 1. Keyword energy has no stable decreasing rank trend

Across-layer mean keyword curves remain close to 0.05 per 5% rank bin. Median energy captured by the top 10% of directions is approximately 10%, rather than a large majority. This near-uniform aggregate should not be read as uniformity in every layer; individual layer head-10% energy ranges from about 9.23% to 13.81%.

| Model | Module | Median keyword-enrichment rho, original rank | Median keyword-enrichment rho, sigma-neutral rank | Median keyword energy in top 10% |
|---|---|---:|---:|---:|
| Qwen3-4B | up_proj | 0.0103 | -0.0029 | 10.12% |
| Qwen3-4B | down_proj | 0.0042 | -0.0034 | 10.04% |
| Qwen3-8B | up_proj | 0.0022 | 0.0006 | 9.99% |
| Qwen3-8B | down_proj | -0.0016 | 0.0025 | 10.01% |
| Qwen3-14B | up_proj | -0.0018 | -0.0020 | 10.01% |
| Qwen3-14B | down_proj | 0.0044 | 0.0041 | 10.05% |

Positive rho would support greater keyword enrichment in high-scoring directions. The small magnitudes and mixed signs do not establish such a transferable monotone pattern. The negative result also persists under centering and the alternative Down direct-logit rank in the saved statistics; weak correlations are not treated as exact equality or evidence of no relationship.

## 2. All-input tokens show a leading-rank peak that keywords largely lack

After explicit sigma normalization, every model/module average has elevated all-position energy in the first 5% bin. The peak weakens when repeated token IDs receive equal weight, and is much smaller or absent for the keyword subset.

| Model | Module | All positions: first 5% | Unique IDs: first 5% | Keywords: first 5% | Vocabulary: first 5% |
|---|---|---:|---:|---:|---:|
| Qwen3-4B | up_proj | 5.80% | 5.47% | 5.11% | 5.29% |
| Qwen3-4B | down_proj | 5.81% | 5.51% | 5.12% | 5.34% |
| Qwen3-8B | up_proj | 7.31% | 6.00% | 5.03% | 5.02% |
| Qwen3-8B | down_proj | 5.92% | 5.46% | 4.99% | 5.01% |
| Qwen3-14B | up_proj | 6.22% | 5.66% | 5.06% | 5.02% |
| Qwen3-14B | down_proj | 5.87% | 5.46% | 5.05% | 5.03% |

For 8B Up, for example, the leading bin carries 7.31% of all-position energy, 6.00% for unique IDs, 5.03% for keywords and 5.02% for the vocabulary. Therefore the all-token peak is not entirely explained by the vocabulary reference, but it is also not evidence that the selected semantic keywords are concentrated there. Repetition demonstrably changes the aggregate. Which token categories account for the remaining difference has not been isolated.

## 3. Head-and-tail peaks are not a universal pruning law

Changing from the original score to the score divided by sigma reorders directions and changes endpoint patterns. In the sigma-neutral all-token average, leading-rank concentration is clearer than tail-rank concentration. Keyword averages remain mostly flat. Specific U-shaped examples cannot be generalized to every model, layer or score definition. The pure singular-value ordering is a different reference ordering and is not removed by merely normalizing projection vectors.

## 4. Implication for a pruning method

These results do not support pruning later DEUs on the grounds that they represent progressively less input-keyword content. Small singular value, small first-order contribution, small embedding projection and causal dispensability are different quantities. The stable observation here is the separation between all-token concentration and weak keyword concentration. It motivates checking token/category contributions and context-dependent interventions before using either projection metric as a pruning criterion. These experiments alone do not establish distributed semantic encoding or prove that grouping is superior.

## Limits and evidence

The ranking comparison uses one fixed ARC input, although the preceding singular-value-rank experiment reused 128 inputs across eight datasets. Those 128 inputs do not turn this new gradient-ranking result into an eight-task validation. Removing the explicit local sigma factor does not erase indirect weight dependence of activations and gradients. Static embedding alignment is not contextual semantic representation or causal importance. Cross-layer summaries can conceal layer-specific effects.

[Front-bin data](front_bin_summary.csv), [full experiment report](../report.md), all comparison statistics (local archive), [cross-layer keyword summaries](../cross_layer_summary.csv).

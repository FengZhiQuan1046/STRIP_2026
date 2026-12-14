# The-token DEU projection energy across model layers

This preliminary analysis uses the original static token-projection energy definition, not the later attention-probability experiment. All values are read from the completed exact per-layer token-energy CSV. No model inference, training, or GPU computation is required.

![The-token energy](the_energy_by_layer.png)

![Adjacent-layer energy change](the_energy_change_by_layer.png)

![Vocabulary-relative energy](the_enrichment_by_layer.png)

For layer $\ell$ and its top-5% DEU set $B_\ell$, $E_{\ell}(\mathrm{the})=\sum_{i\in B_\ell}(\hat e_{\mathrm{the}}^Tq_{\ell i})^2$. Up uses right singular directions and Down uses left singular directions. Directions are ranked independently per layer by the sigma-neutral native-gradient score.

The input is the fixed ARC brain-protection prompt. ID 279 is decoded as a leading space plus the and appears at positions 4, 12, 19, 25 and 31. These occurrences have the same static embedding and therefore the same energy under this definition. They are not five contextualized energy traces. The projection energy excludes occurrence-frequency weighting and is distinct from attention weights and output-message norm shares.

Every figure includes the all-input-token reference as a blue dashed line. It uniformly averages all 37 valid input positions, retaining repeated token occurrences, on the same ranked directions. The enrichment and adjacent-layer-change figures apply their transformations to both the-token and all-input curves.

| Model | Module | First layer | Final layer | Maximum | Peak layer |
|---|---|---:|---:|---:|---:|
| Qwen3-14B | down_proj | 6.54% | 7.22% | 10.27% | 36 |
| Qwen3-14B | up_proj | 12.89% | 8.15% | 12.89% | 0 |
| Qwen3-4B | down_proj | 5.20% | 10.99% | 13.16% | 32 |
| Qwen3-4B | up_proj | 4.64% | 14.23% | 14.23% | 35 |
| Qwen3-8B | down_proj | 8.64% | 5.91% | 12.03% | 33 |
| Qwen3-8B | up_proj | 4.50% | 6.61% | 28.29% | 4 |

All plots have English axes, legends and footer explanations. Every layer is shown without smoothing. Differences across layers describe alignment with independently ranked layer-specific bases, not causal information transfer.

[Per-layer raw values](the_energy_by_layer.csv), [summary](depth_summary.csv). Source: `preliminary/results/20261210_005139_input_token_peak_depth_v1/per_layer_token_energy.csv`.

# Newline and colon projection energy across model depth

![Token energy by layer](token_energy_by_layer.png)

## Definition and scope

We reuse the completed fixed-input token attribution experiment. No model inference or new gradient capture is performed. The prompt is the same ARC brain-protection question plus four answer options and Answer:. The plots show all Up/Down layers in Qwen3-4B, 8B and official 14B (the previous proxy for requested 13B).

For layer $\ell$, let $B_\ell$ be the highest-ranked 5% direction bin under $|c_{\ell,i}|/\sigma_{\ell,i}$. The primary measurement is
$$e_{t,\ell}=\sum_{i\in B_\ell}(\hat e_t^Tq_{\ell,i})^2,\qquad R_{t,\ell}=e_{t,\ell}/e_{\mathrm{vocab},\ell}.$$

Frequency-weighted excess is $\Delta_{t,\ell}=\frac{n_t}{37}(e_{t,\ell}-e_{\mathrm{vocab},\ell})$, with newline count 4, colon count 5 and leading-space the count 5.

All plots use static INPUT EMBEDDING vectors. Those vectors do not change with layer; each layer has its own singular-vector basis and independently ranked direction set. Thus these are layer-dependent geometric alignments, not measurements of a contextual token representation accumulating energy through the network. Total energy over ALL directions is about one at every layer; only the distribution among rank bins changes.

## Broad observations

- **No universal monotonic depth trend.** 4B Up concentrates newline and colon strongly at the final layer. 8B/14B Up have pronounced early peaks, while newline also becomes strongly concentrated again at the final layer.
- **Down has a recurring near-final peak followed by a final-layer drop.** Newline and colon peak together at layer 31 in 4B, layer 33 in 8B and layer 35 in 14B, before their final layers 35, 35 and 39.
- **The changes are not fully explained by whole-vocabulary geometry.** The normalized curves show substantial enrichment at several peaks. For example, final-layer Up newline enrichment is about 4.91x for 8B and 5.15x for 14B.
- Endpoint comparisons alone can miss the large internal peaks. Inspect the unsmoothed trajectories and peak-layer table; layer correlations below are descriptive and do not prove a monotonic or causal trend.

## Per-token energy in the leading 5% of DEUs

| Model | Module | Token | First-layer energy | Last-layer energy | Maximum energy | Peak layer (zero-based) | Early-third mean | Late-third mean |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | up_proj | `[NL]` | 6.71% | 19.28% | 19.28% | 35 | 6.14% | 9.71% |
| Qwen3-4B | up_proj | `:` | 6.25% | 18.97% | 18.97% | 35 | 5.42% | 8.87% |
| Qwen3-4B | down_proj | `[NL]` | 4.94% | 6.08% | 19.46% | 31 | 5.44% | 11.88% |
| Qwen3-4B | down_proj | `:` | 5.10% | 6.04% | 21.51% | 31 | 4.66% | 9.17% |
| Qwen3-8B | up_proj | `[NL]` | 5.41% | 24.51% | 27.39% | 4 | 11.32% | 10.79% |
| Qwen3-8B | up_proj | `:` | 8.42% | 10.74% | 26.16% | 4 | 13.21% | 7.78% |
| Qwen3-8B | down_proj | `[NL]` | 10.93% | 5.59% | 18.11% | 33 | 6.43% | 10.82% |
| Qwen3-8B | down_proj | `:` | 7.71% | 6.83% | 14.18% | 33 | 6.30% | 9.24% |
| Qwen3-14B | up_proj | `[NL]` | 6.73% | 25.65% | 32.26% | 5 | 13.07% | 10.68% |
| Qwen3-14B | up_proj | `:` | 13.34% | 9.04% | 13.34% | 0 | 8.28% | 6.60% |
| Qwen3-14B | down_proj | `[NL]` | 9.14% | 6.12% | 27.86% | 35 | 6.05% | 14.04% |
| Qwen3-14B | down_proj | `:` | 6.75% | 5.86% | 12.92% | 35 | 5.75% | 8.23% |

Early and late phases use the same floor(L/3) number of layers. [NL] denotes the exact standalone newline ID; the different combined question-mark/newline token is not merged with it. Leading-space the is included in the figures and CSV as a supporting comparison.

## Figures and raw data

- [Primary per-token energy trajectories](token_energy_by_layer.png): unsmoothed values for every layer; black is the matching vocabulary reference.
- [Vocabulary-normalized trajectories](token_enrichment_by_layer.png): ratios isolate concentration beyond the reference geometry.
- [Frequency-weighted excess contributions](peak_excess_by_layer.png): how much each token contributes to the all-input leading-bin excess at each layer.
- [Newline rank-by-depth heatmap](newline_rank_depth_heatmap.png) and [colon rank-by-depth heatmap](colon_rank_depth_heatmap.png): all twenty rank bins, not only the leading bin.
- [Per-layer selected-token records](per_layer_token_energy.csv), [summary statistics](depth_summary.csv), [source experiment report](../20261210_003911_input_token_peak_attribution_v1/report.md).

## Interpretation limits

The high-ranking direction set changes in each layer. These curves do not trace an identical DEU across layers and do not establish links or dependence between DEUs. The sigma normalization removes an explicit local score factor, not all indirect weight dependence. Token-vector concentration alone cannot show why the model learned this geometry, whether formatting causes answer changes, or which DEUs are safe to prune. There is only one fixed input; none of these depth patterns has been validated across tasks here.

# Input-token cluster energy versus DEU score and model depth

This preliminary experiment answers a different question from SVD-rank aggregation: it sorts native DEUs by the first-order correct-option-margin score for the SAME fixed input, then compares shallow/middle/deep layers. Every lexical cluster present in the input is included, rather than one TF-IDF-selected cluster.

## Main figures: absolute DEU contribution order

![Input-cluster energy by DEU score](absolute/cluster_span_by_deu_score_rank.png)

![High/low-score energy across layers](absolute/cluster_span_by_layer.png)

![Depth-band bar comparison](absolute/depth_band_top_vs_bottom_energy.png)

## Energy definition

Let $C_x$ contain all original lexical cluster IDs with input counts greater than zero. Their unit centroid columns form $B_x$. An orthonormal basis $Q_x$ spans those columns. For a unit native DEU direction $d_{\ell i}$, define $e_{\ell i}=\|Q_x^T d_{\ell i}\|_2^2$. Its normalized rank-bin energy is $P_{\ell b}=\sum_{i\in R_{\ell b}}e_{\ell i}/\sum_j e_{\ell j}$. All twenty bins sum to one.

The input has nine matched lexical cluster IDs in each model. Up uses native right singular vectors and Down native left singular vectors, both in hidden space. Every complete layer basis satisfies sum_i e_i approximately rank(Q_x), verified numerically. Because the centroid dictionary is oblique, its inverse-coordinate squares cannot be called physical energy; the new span projection avoids that problem.

The centroid control is $\sum_{c\in C_x}w_c(b_c^Td_{\ell i})^2$, with input-occurrence weights summing to one. It also sums to approximately one across all DEUs. Individual centroid overlaps are not disjoint energy components.

Only words matched by the original lexical dictionary and morphology rules contribute cluster IDs. Stopwords, formatting and unmatched subword strings are not assigned fabricated clusters. Exact selected clusters, representative words, counts and the input are saved per model.

## Ranking controls

| Order | Score, largest first | Figures |
|---|---|---|
| absolute | Absolute native DEU contribution | [rank curves](absolute/cluster_span_by_deu_score_rank.png), [layers](absolute/cluster_span_by_layer.png), [depth bars](absolute/depth_band_top_vs_bottom_energy.png), [legacy coordinate control](absolute/legacy_coordinate_share_by_deu_score_rank.png) |
| sigma_neutral | Absolute DEU contribution / sigma | [rank curves](sigma_neutral/cluster_span_by_deu_score_rank.png), [layers](sigma_neutral/cluster_span_by_layer.png), [depth bars](sigma_neutral/depth_band_top_vs_bottom_energy.png), [legacy coordinate control](sigma_neutral/legacy_coordinate_share_by_deu_score_rank.png) |
| signed | Signed native DEU contribution | [rank curves](signed/cluster_span_by_deu_score_rank.png), [layers](signed/cluster_span_by_layer.png), [depth bars](signed/depth_band_top_vs_bottom_energy.png), [legacy coordinate control](signed/legacy_coordinate_share_by_deu_score_rank.png) |

Absolute score uses the magnitude of the native first-order margin contribution summed over input positions. Sigma-neutral divides it by the corresponding singular value at fixed original activations and gradients. Signed order places positive contributors before negative ones. No energy is multiplied by those scores or by singular values. The old complete native score arrays are reused, not the cached surrogate from another input.

## Depth summary: absolute-score order

| Model | Module | Depth | Layers | Top-score 10% energy | Bottom-score 10% energy | Mean top/bottom ratio |
|---|---|---|---:|---:|---:|---:|
| Qwen3-14B | down_proj | deep | 13 | 10.05% | 10.04% | 1.002 |
| Qwen3-14B | down_proj | middle | 13 | 9.86% | 10.05% | 0.982 |
| Qwen3-14B | down_proj | shallow | 14 | 10.13% | 10.00% | 1.013 |
| Qwen3-14B | up_proj | deep | 13 | 9.92% | 10.06% | 0.987 |
| Qwen3-14B | up_proj | middle | 13 | 9.86% | 10.12% | 0.975 |
| Qwen3-14B | up_proj | shallow | 14 | 10.76% | 9.62% | 1.151 |
| Qwen3-4B | down_proj | deep | 12 | 10.10% | 9.99% | 1.012 |
| Qwen3-4B | down_proj | middle | 12 | 9.89% | 10.00% | 0.991 |
| Qwen3-4B | down_proj | shallow | 12 | 10.08% | 9.88% | 1.023 |
| Qwen3-4B | up_proj | deep | 12 | 10.33% | 9.70% | 1.065 |
| Qwen3-4B | up_proj | middle | 12 | 9.96% | 10.00% | 0.996 |
| Qwen3-4B | up_proj | shallow | 12 | 10.17% | 9.70% | 1.049 |
| Qwen3-8B | down_proj | deep | 12 | 10.00% | 10.09% | 0.992 |
| Qwen3-8B | down_proj | middle | 12 | 9.93% | 10.20% | 0.974 |
| Qwen3-8B | down_proj | shallow | 12 | 10.20% | 9.92% | 1.029 |
| Qwen3-8B | up_proj | deep | 12 | 10.04% | 10.02% | 1.002 |
| Qwen3-8B | up_proj | middle | 12 | 9.90% | 10.14% | 0.977 |
| Qwen3-8B | up_proj | shallow | 12 | 10.56% | 9.81% | 1.097 |

## Reading guide and raw data

- X in rank curves sorts the SAME fixed-input DEU score from largest to smallest: Absolute native DEU contribution. It is NOT singular-value order. Curves have twenty 5%-of-directions bins.
- The fixed ARC input selects ALL nine matched lexical clusters in each model. Cluster IDs differ across models; all selected IDs, matched words, counts and checkpoint revisions are saved.
- Physical energy uses the squared projection of each unit native DEU direction onto the span of the selected input-cluster centroids, orthonormalized within that span. Up uses V directions; Down uses U directions.
- For each layer, energy is normalized across ALL DEUs before binning; the twenty rank bins sum to 100%. Gray is the exact equal-per-direction reference, approximately 5% per bin.
- Shallow/middle/deep follow target layer index split into thirds: 0–11/12–23/24–35 for 4B/8B, and 0–13/14–26/27–39 for 14B. Layers are averaged equally within each band.
- Raw/stable centroid-inverse coordinate shares are separate non-energy controls. The frequency-weighted centroid control instead averages squared alignment to each selected unit centroid; it is not a disjoint decomposition across clusters.
- The score is a first-order correct-option-margin contribution for this one input; it is not a measured ablation effect or a task-wide law. No energy is multiplied by the score or singular value.
- Only original cached singular vectors, gradient scores and clusters are reused. No full-model forward/backward pass, clustering, or training is repeated.
- Means weight layers equally. Shading is 10th–90th percentile layer variation, not a confidence interval. Physical projection-energy rank curves and coordinate-share controls have separate axes and files.
- The fixed input includes the answer choices and Answer: but not the correct answer. The ranking objective uses the known correct option, so this is a labeled sensitivity diagnostic, not an unlabeled deployment rule.

All layer/bin data (local archive), [per-layer top/bottom summaries](all_layer_summary.csv), [depth-band rank curves](depth_band_rank_curves.csv), [depth-band summary](depth_band_summary.csv). Per-direction energies, raw scores and coefficient controls are retained in central ignored NPZ storage. Original large arrays remain unchanged.

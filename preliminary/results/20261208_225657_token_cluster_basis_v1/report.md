# Token-cluster reference coordinates for native DEU directions

[All-layer averages and layer-wise overview figures](../20261211_145426_embedding_cluster_all_layers_v1/report.md).


## Questions and scope

1. How many Up detector / Down effector directions are dominated by one lexical cluster? 2. Do middle-singular-rank directions reuse or vary smoothly along lexical clusters prominent among leading-rank directions? This is a static weight-space experiment. It does not use inputs, infer task importance from singular rank, or equate coordinate concentration with validated interpretability.

## Reproducible method

- English WordNet noun/verb/adjective/adverb lemmas with 3–24 ASCII letters; remove sklearn English stopwords. Match standalone decoded vocabulary strings after Unicode NFKC, whitespace stripping and casefolding. Deduplicate lexical forms, preferring a leading-space token then lowercase. Tokenization still permits context-dependent subword uses. This is a reproducible lexical-meaning proxy, not a guarantee of physical concreteness, a single sense, or multilingual completeness.
- Center the selected INPUT embedding vectors by their lexical mean, then L2-normalize each vector. Spherical k-means uses exactly hidden_size clusters, with seeds 17 and 37; preserve nonempty clusters by documented least-fit-token transfers. Every centroid is normalized. All cluster members and representative words are retained. No original model or SAE is trained; clustering is data-dependent optimization.
- Each cluster contributes one centroid column to B. B is square but generally oblique. Vector-expansion coordinates are C=B^+D, not B^T D. For Up detectors the functional weights after changing hidden coordinates h=Bc are B^T v; these are different from expanding v itself in B. Token dot products obey c_token^T (B^T B) c_direction, so cosine between raw coefficient vectors is only a coordinate-profile diagnostic, not physical semantic cosine. Full lexical token coordinates are retained separately. Raw float64 pseudoinverse uses rcond=1e-10; stable control truncates at 1e-4. Also retain centroid projections, nearest orthogonal-basis coordinates and the second clustering seed. Basis condition number, numerical ranks and reconstruction errors are mandatory diagnostics. Orthogonalized control axes are mixtures of clusters, not pure token axes.
- Decompose EVERY layer's up_proj and down_proj with FP32 reduced SVD, verify reconstruction. Up uses right singular vectors, Down uses left singular vectors: both are in hidden space. Intermediate-space singular vectors are outside this embedding dictionary. Rank is zero-based descending singular value. Canonical sign makes the largest-absolute lexical alignment positive. Sign-invariant magnitude continuity is primary.
- Primary absolute coordinate dominance requires top |C| / sum |C| >=0.50 AND top/second >=2. Report coefficient-square shares, entropy, stable-inverse / seed controls and positive/negative top-20 token cluster purity separately. Coefficient-square share is NOT explained physical vector energy for an oblique basis. Also compare isotropic random directions transformed by the same inverse, because ill-conditioning can create artificial dominance.
- Key clusters are selected only from the leading 10% of SVD directions' top-20 lexical token lists (both signs). Middle ranks are 25–75%. Measure both canonical-sign and magnitude-profile adjacent cosine, dominant-cluster persistence, and nearest leading-rank profile similarity. Compare order continuity against 100 global and within-decile rank permutations. Compare middle-rank key-cluster mass with 200 size-matched random key sets. Module-summary continuity p-values receive Benjamini–Hochberg correction across layers and Up/Down within each model/coordinate family; partial-run q-values are provisional. A smoothed plot alone is not evidence; sign and nearly degenerate singular subspaces can alter individual directions.
- Original NaNA-style signed token-rank heatmaps retain token text in every cell. Cluster-coordinate heatmaps put representative words/cluster IDs in every cell. Every figure includes an English reading guide. Filtered normalized-embedding readouts differ from original unfiltered/raw vocabulary projections. For Qwen3 the LM head is untied; the primary Down coordinate system here follows the user's INPUT-embedding dictionary, and is not claimed to be the same as an LM-head readout.
- Existing fully rated Down direction records may be joined by layer/rank (High if either sign is High); no new API judging is performed. Missing labels and Up labels remain unknown. A non-dominant direction is called mixed-coordinate, not automatically non-interpretable.
- Raw directions, all coordinates, centroids, inverse matrices and labels are stored under central ignored npz_artifacts. Detailed per-layer files are stored in the local archive. Qwen3-14B fills the project's existing requested 13B slot.

## Input-specific TF-IDF follow-up

[Fixed-input cluster selection and single-cluster curves](input_tfidf/report.md). Each new input_tfidf_cluster_curve.png is in the same folder as key_clusters_rank_continuity.png.

## Results

### Qwen3-4B

Status: `{'state': 'complete', 'modules': 72}`

Lexical tokens: 14600; clusters: 2560; basis condition: 1.46e+04; raw / stable numerical ranks: 2560 / 2558. Singleton clusters: 114. Clusters with >=16 members (required for 80% of a 20-token list): 10.

| Module | Analyzed directions | Raw dominant | Stable dominant | Projection dominant | Top-token purity >=80% |
|---|---:|---:|---:|---:|---:|
| up_proj | 92160 | 0 | 0 | 0 | 0 |
| down_proj | 92160 | 0 | 0 | 0 | 0 |

Existing native-direction rating coverage (only fully judged Down components are classified): `{'High': {'count': 0, 'dominant': 0}, 'NotHigh': {'count': 0, 'dominant': 0}, 'Unrated': {'count': 92160, 'dominant': 0}, 'UnavailableForUp': {'count': 92160, 'dominant': 0}}`. NotHigh includes Medium/Low/null and is not a proof of absent information. Filtered-cluster readout differs from the original rating vocabulary.

Isotropic-direction null dominant fraction: raw=0.0000, stable=0.0000. Compare against this before interpreting coordinate concentration.

Random-direction controls (local archive)


![Dominance and continuity](Qwen3-4B/dominance_and_continuity.png)

![Dominance by singular rank](Qwen3-4B/dominance_by_svd_rank.png)

[Module metrics](Qwen3-4B/module_summary.csv) · Cluster members (local archive)


### Qwen3-8B

Status: `{'state': 'complete', 'modules': 72}`

Lexical tokens: 14600; clusters: 4096; basis condition: 6.77e+05; raw / stable numerical ranks: 4096 / 4091. Singleton clusters: 493. Clusters with >=16 members (required for 80% of a 20-token list): 1.

| Module | Analyzed directions | Raw dominant | Stable dominant | Projection dominant | Top-token purity >=80% |
|---|---:|---:|---:|---:|---:|
| up_proj | 147456 | 0 | 0 | 0 | 0 |
| down_proj | 147456 | 0 | 0 | 0 | 0 |

Existing native-direction rating coverage (only fully judged Down components are classified): `{'High': {'count': 0, 'dominant': 0}, 'NotHigh': {'count': 0, 'dominant': 0}, 'Unrated': {'count': 147456, 'dominant': 0}, 'UnavailableForUp': {'count': 147456, 'dominant': 0}}`. NotHigh includes Medium/Low/null and is not a proof of absent information. Filtered-cluster readout differs from the original rating vocabulary.

Isotropic-direction null dominant fraction: raw=0.0000, stable=0.0000. Compare against this before interpreting coordinate concentration.

Random-direction controls (local archive)


![Dominance and continuity](Qwen3-8B/dominance_and_continuity.png)

![Dominance by singular rank](Qwen3-8B/dominance_by_svd_rank.png)

[Module metrics](Qwen3-8B/module_summary.csv) · Cluster members (local archive)


### Qwen3-14B

Status: `{'state': 'complete', 'modules': 80}`

Lexical tokens: 14600; clusters: 5120; basis condition: 7.57e+05; raw / stable numerical ranks: 5120 / 5110. Singleton clusters: 1083. Clusters with >=16 members (required for 80% of a 20-token list): 1.

| Module | Analyzed directions | Raw dominant | Stable dominant | Projection dominant | Top-token purity >=80% |
|---|---:|---:|---:|---:|---:|
| up_proj | 204800 | 0 | 0 | 0 | 0 |
| down_proj | 204800 | 0 | 0 | 0 | 0 |

Existing native-direction rating coverage (only fully judged Down components are classified): `{'High': {'count': 93, 'dominant': 0}, 'NotHigh': {'count': 83744, 'dominant': 0}, 'Unrated': {'count': 120963, 'dominant': 0}, 'UnavailableForUp': {'count': 204800, 'dominant': 0}}`. NotHigh includes Medium/Low/null and is not a proof of absent information. Filtered-cluster readout differs from the original rating vocabulary.

Isotropic-direction null dominant fraction: raw=0.0000, stable=0.0000. Compare against this before interpreting coordinate concentration.

Random-direction controls (local archive)


![Dominance and continuity](Qwen3-14B/dominance_and_continuity.png)

![Dominance by singular rank](Qwen3-14B/dominance_by_svd_rank.png)

[Module metrics](Qwen3-14B/module_summary.csv) · Cluster members (local archive)


## Conclusion policy

Continuity claims require excess over shuffled-order controls and agreement with stable/projection controls. Raw-coordinate dominance that disappears after truncation or resembles isotropic random directions may be a basis-conditioning artifact. Clusters and directions do not correspond one-to-one to concepts; rank-midpoint effects are not evidence of task importance or safe pruning.

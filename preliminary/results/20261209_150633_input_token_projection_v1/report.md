# Direct projection of input tokens onto native DEU directions

Status: `{'state': 'complete'}`

## Hypothesis, not an imposed curve

Test whether later-ranked DEUs carry less input-token or keyword embedding energy. No clustering is performed or read. Existing cached singular vectors are reused; cluster assignments, centroids and oblique coordinates are not used. Flat and opposite trends remain results.

$$a_{t,i}=\left(\frac{e_t}{\|e_t\|}\right)^T q_i,\quad E_i(x)=\sum_{t\in x}w_t a_{t,i}^2,\quad \sum_i E_i(x)\approx1.$$

q_i is a unit Up right singular vector or Down left singular vector. Primary projections are NOT multiplied by singular values or contribution scores. SVD rank and fixed-input native-gradient / Down direct-logit SCA ranks are displayed separately. Native scores are reused from the preceding exact-basis forward/backward capture for the same fixed brain-protection ARC input.

## Protocol

- Three models: Qwen3-4B, 8B and 14B (the existing proxy for requested 13B), all layers and Up/Down. Load only safetensors embedding / LM-head tensors. Input embeddings are primary for both modules; add an LM-head sensitivity analysis for Down only when untied. Qwen3-4B shares the two matrices, while 8B/14B do not; tied weights are not counted as independent controls.
- Reuse 16 prior test inputs per each of eight reasoning datasets (128), plus their exact original token IDs and offsets. The fixed example is Which body system protects the brain from getting bumped? Background IDF uses 16 training prompts per dataset, excluding evaluation responses. These cases have been analyzed before; this is descriptive replication, not a new preregistered data split.
- Directly project EVERY non-special input position, including repeated tokens. Also average over unique IDs to control repetition. Select content words by ordinary word TF-IDF, top five plus all cutoff ties, then map every overlapping BPE piece by character offsets. Distribute a word's score across its occurrences/pieces before normalizing. A BPE-ID TF-IDF key set provides an alternative definition. No projection, rank, model answer or cluster selects the keywords.
- All input/key weights sum to one; do not compare unnormalized sums over unequal numbers of tokens. Orthogonal SVD axes make squared unit-token projections a physical energy partition, unlike oblique cluster-coefficient squares. Assert input energy sums to one within 1e-3.
- Vocabulary references average over every tokenizer non-special ID with nonzero vector norm. Compute full-vocabulary second moments, not a selected lexical subset. Enrichment divides input-bin energy by vocabulary-bin energy. A raw decline shared by the vocabulary is global geometry, not input specificity. Centered-and-renormalized vectors remove the global token-vector mean as a sensitivity control.
- Fixed-input keyword nulls use 199 random sets preserving unique-piece count and weights, matching decoded token class/leading-space status and background document-frequency bins. Exclude actual input tokens. Fallback counts and exact sets are saved. Null envelopes are not confidence intervals.
- Spearman associations use 199 whole-rank-block permutations and BH only across case/metric comparisons in the same group. Within-layer/model dependence and multiple groups limit formal significance. Singular-rank corpus plots include every retained case, not just examples that decline.
- Plot X is descending score-rank percentile, 0 = highest. Each point SUMS energy in a 5%-of-directions bin; 20 points sum to approximately one. RMS-dot panels have different units and are labeled. A downward trend supports earlier geometric concentration; it does not prove importance, causality or safe pruning.
- Raw projections on the union of observed/null token IDs, norms, vocabulary geometry, per-input energy vectors, matched sets, offsets and keywords are retained under central ignored NPZ storage. CSV/JSON/figures remain visible. No model or SAE training occurs.

## Results and figure index

### Qwen3-4B

Status: `{'state': 'complete', 'groups': 180}`. Completed groups: 180.

[Across-layer overview](Qwen3-4B/rank_projection_overview.png)

Fixed-input keyword set: **brain, bumped, circulatory, getting, nervous, protects, skeletal**. All top-score ties are included.


### Qwen3-8B

Status: `{'state': 'complete', 'groups': 288}`. Completed groups: 288.

[Across-layer overview](Qwen3-8B/rank_projection_overview.png)

Fixed-input keyword set: **brain, bumped, circulatory, getting, nervous, protects, skeletal**. All top-score ties are included.


### Qwen3-14B

Status: `{'state': 'complete', 'groups': 320}`. Completed groups: 320.

[Across-layer overview](Qwen3-14B/rank_projection_overview.png)

Fixed-input keyword set: **brain, bumped, circulatory, getting, nervous, protects, skeletal**. All top-score ties are included.


## Trend interpretation

[All trend summaries](trend_summary.csv). Positive rho means earlier high-score directions have larger values. Check whether this persists for input/vocabulary enrichment and centered controls; raw energy decline alone is insufficient for an input-specific claim. No positive conclusion is presumed.

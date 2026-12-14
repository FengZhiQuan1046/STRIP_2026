# Input-specific cluster curves selected by TF-IDF-style relevance

The cluster is selected from the actual tokenized input and background text. SVD curves are not used in selection. This is lexical specificity, not evidence that the model causally needs the selected cluster.

## Scoring

For each model, map input words to its existing seed-17 lexical clusters. Apply NFKC/casefold and exact dictionary matching, then deterministic WordNet exception/suffix fallback (noun, verb, adjective, adverb). The fallback is not contextual sense disambiguation. Use a common fixed ARC-Challenge test case across all three models. The IDF corpus contains 16 training inputs from each of eight reasoning datasets, with the query excluded. Count only actual prompt tokens; never use the ground-truth response.

$$s(c,x)=\frac{n(c,x)}{\sum_j n(j,x)}\left[1+\log\frac{129}{1+df_{doc}(c)}\right]\left[1+\log\frac{8}{1+df_{other\ tasks}(c)}\right].$$

The second factor downweights clusters common across 128 documents. The third downweights clusters found in the seven datasets other than the query task. An unseen cluster gets the largest IDF; this does not establish that it is representative of the target task. Larger clusters can match more words; cluster sizes and all scores are retained. Select the highest score (ties: input count, then cluster ID). Keep this cluster fixed across all layers and both modules of that model. Cluster IDs are model-specific.

## Figures and raw data

### Qwen3-4B

Status: `{'state': 'complete', 'figures': 72, 'selected_cluster': 540}`. Selected cluster: **C540**, matched input words: **brain**. Representatives: cerebral, brain, cortical, cere, cortex.

Task: `arcc`. Case: `8dc80eb2c7619de5f9b7869fd2a72df38287637692779c7a211bfc0d2dfd18f4`. Score: 2.00499; input count: 1; document frequency: 0/128; other-task frequency: 0/7.

Actual input:

```text
Which body system protects the brain from getting bumped?
A: the circulatory system
B: the nervous system
C: the skeletal system
D: the digestive system
Answer:
```

Top-score ties: **3** (brain, nervous, bump). One is shown by deterministic tie-break; it is not claimed uniquely necessary. See ties (local archive).

[Full selection metadata](Qwen3-4B/selection.json) · All cluster scores (local archive)


### Qwen3-8B

Status: `{'state': 'complete', 'figures': 72, 'selected_cluster': 68}`. Selected cluster: **C68**, matched input words: **skeletal**. Representatives: structural, elemental, functional, skeletal, genetic.

Task: `arcc`. Case: `8dc80eb2c7619de5f9b7869fd2a72df38287637692779c7a211bfc0d2dfd18f4`. Score: 2.00499; input count: 1; document frequency: 0/128; other-task frequency: 0/7.

Actual input:

```text
Which body system protects the brain from getting bumped?
A: the circulatory system
B: the nervous system
C: the skeletal system
D: the digestive system
Answer:
```

Top-score ties: **4** (skeletal, protect, bump, nervous). One is shown by deterministic tie-break; it is not claimed uniquely necessary. See ties (local archive).

[Full selection metadata](Qwen3-8B/selection.json) · All cluster scores (local archive)


### Qwen3-14B

Status: `{'state': 'complete', 'figures': 80, 'selected_cluster': 198}`. Selected cluster: **C198**, matched input words: **protect**. Representatives: protect, protecting, protection.

Task: `arcc`. Case: `8dc80eb2c7619de5f9b7869fd2a72df38287637692779c7a211bfc0d2dfd18f4`. Score: 2.00499; input count: 1; document frequency: 0/128; other-task frequency: 0/7.

Actual input:

```text
Which body system protects the brain from getting bumped?
A: the circulatory system
B: the nervous system
C: the skeletal system
D: the digestive system
Answer:
```

Top-score ties: **4** (protect, nervous, bump, skeletal). One is shown by deterministic tie-break; it is not claimed uniquely necessary. See ties (local archive).

[Full selection metadata](Qwen3-14B/selection.json) · All cluster scores (local archive)


## Reading the curve

The input changes which cluster is selected; it does not change the stored static SVD curves. The upper panel shows signed oblique-basis coefficients. The middle panel shows their absolute share among all clusters. Blue is the original inverse, orange the truncated inverse. The lower panel shows the centroid cosine projection, a different quantity. Faint traces retain every rank; thick traces are moving means and do not prove continuity. All x axes are descending-singular-value rank, not layer or token rank. Every figure includes an English reading guide.

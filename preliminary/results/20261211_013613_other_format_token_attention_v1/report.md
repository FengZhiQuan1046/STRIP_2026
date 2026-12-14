# Attention sources of formatting tokens other than newline and colon

This is a preliminary experiment extending the cached attention analysis of the same fixed ARC prompt in Qwen3-4B/8B/14B. The five additional queries are p10 A, p17 B, p23 C, p29 D and p35 Answer. Newline-containing tokens and colons are excluded from this query set.

![Attention source summary](attention_source_summary.png)

![Output-message magnitude control](message_norm_source_summary.png)

![Per-token source-category averages, every layer](attention_category_per_token_by_layer.png)

## Protocol and interpretation

Reuse complete saved attention probabilities A and value projections V. No new model forward/backward pass, training, or generation is run. GPU1 only multiplies cached A/V messages by W_o weights read from the exact original checkpoint revision. A saved newline query is reproduced in each layer as a numerical control. The ongoing NLG job is not stopped.

$a_{\ell qk}=H^{-1}\sum_h\widetilde A_{\ell hqk}$, where each original attention row is normalized in FP32. $M(G)=\sum_{k\in G,k\le q}a_{\ell qk}$; per-token mean is $M(G)/|G\cap\{0,\ldots,q\}|$. Empty categories have missing per-token means.

The output-message control normalizes $\|W_o\operatorname{concat}_h(A_{hqk}V_{hk})\|_2$ across source positions. It is a message-magnitude share, not explained energy: source vectors can cancel. Bias is excluded.

Six disjoint source groups are self, newline, colon, other formatting positions, first input position p0 Which, and remaining lexical positions. A source cannot be counted twice. The first position is separated explicitly so a large fixed-position weight is not silently described as broad semantic content.

Grammatical/TF-IDF source categories intentionally overlap and are not a partition. Uniform visible BPE-position means are used; previous TF-IDF membership is retained without TF-IDF score weighting. Different queries have different visible prefix lengths and are not position-matched controls.

## Mean source shares across layers

| Model | Query | Self attention | First-position attention | Other positions combined | Self message norm share |
|---|---|---:|---:|---:|---:|
| Qwen3-4B | A | 8.48% | 68.91% | 91.52% | 23.93% |
| Qwen3-4B | B | 7.62% | 58.06% | 92.38% | 16.94% |
| Qwen3-4B | C | 6.49% | 53.61% | 93.51% | 13.46% |
| Qwen3-4B | D | 6.62% | 58.97% | 93.38% | 15.21% |
| Qwen3-4B | Answer | 7.17% | 67.02% | 92.83% | 22.15% |
| Qwen3-8B | A | 8.05% | 68.01% | 91.95% | 21.03% |
| Qwen3-8B | B | 6.53% | 58.72% | 93.47% | 14.97% |
| Qwen3-8B | C | 5.61% | 54.03% | 94.39% | 11.31% |
| Qwen3-8B | D | 6.15% | 59.53% | 93.85% | 14.89% |
| Qwen3-8B | Answer | 6.59% | 66.23% | 93.41% | 19.51% |
| Qwen3-14B | A | 8.01% | 70.93% | 91.99% | 22.92% |
| Qwen3-14B | B | 5.92% | 61.42% | 94.08% | 14.79% |
| Qwen3-14B | C | 5.21% | 56.41% | 94.79% | 11.60% |
| Qwen3-14B | D | 5.26% | 59.90% | 94.74% | 12.72% |
| Qwen3-14B | Answer | 6.63% | 68.06% | 93.37% | 20.86% |

## Observations for this fixed prompt

- Across the fifteen query/model combinations, the first input position Which receives 53.6%–70.9% of raw attention on average across layers. However, its output-message norm share is only 10.8%–26.6%. A large attention probability does not imply the same share of transmitted message magnitude.
- Contributions are distributed among the self position, previous formatting positions, and lexical positions. The output-message norm control changes their relative proportions substantially; inspect it alongside raw attention.
- Which at position zero is itself contextualized differently at each layer. Neither its probability nor its norm share establishes that the human meaning of Which is the ultimate source of the formatting query representation.

## Individual query figures

Individual query plots are available in the local archive.

## Data and limits

[Source summary](source_summary.csv), [category summary](category_summary.csv), [every source-token mean](per_source_token_summary.csv). Each model directory contains per-layer/per-query source-group, category and source-position CSVs, exact token memberships, checkpoint revision, and reproduction checks. Derived norm arrays use central ignored NPZ storage; the original complete attention array is referenced rather than duplicated.

Attention is direct one-layer routing over contextualized value vectors. A source position can already contain information from earlier tokens. Neither probability nor norm share determines ultimate semantic origin, mutual information, counterfactual token effects, or pruning safety. The first-position result alone does not establish the causal role of the word Which. Only one fixed prompt is measured.

# Attention sources of newline and colon query positions

This experiment runs the original Qwen3-4B/8B/14B base checkpoints with eager attention on the same fixed 37-token ARC prompt. It is a new actual-attention measurement, not a reuse of static DEU embedding projections. No LoRA is attached and no weights are trained.

![Combined summary](attention_summary.png)

![Self versus other sources, every layer](attention_groups_by_layer.png)

![Category averages per token, every layer](attention_category_per_token_by_layer.png)

![Comparing receiver/query categories](query_category_source_comparison.png)

## Definitions

$a_{\ell qk}=H^{-1}\sum_h A_{\ell hqk}$. Each BF16-derived attention row is normalized in FP32 before averaging heads. Only positions $k\le q$ are eligible.

$M_{\ell q}(G)=\sum_{k\in G,k\le q}a_{\ell qk}$ and $\bar a_{\ell q}(G)=M_{\ell q}(G)/|G\cap\{0,\ldots,q\}|$. Empty groups have missing per-token means. Categories intentionally overlap.

As a value/output sensitivity diagnostic, $c_{\ell qk}=W_{o,\ell}\operatorname{concat}_h(A_{\ell hqk}V_{\ell hk})$ and $r_{\ell qk}=\|c_{\ell qk}\|_2/\sum_j\|c_{\ell qj}\|_2$. Message norms are not additive explained energy because the vectors can cancel. The output-projection bias is excluded from source messages.

The four source groups are the exact self/query position, all other newline-containing positions, all other colon positions, and all remaining positions. Newline includes the combined question-mark/newline token; exact token IDs and positions are saved.

Per-token averages use uniform visible BPE source positions, not TF-IDF score weights or word-balanced piece weights. High TF-IDF membership and manual grammatical annotations are inherited unchanged from the earlier fixed-input category experiment. All-input per-token attention equals 1/(q+1) for each normalized attention row.

## Models and per-query figures

- Qwen3-4B: 36 layers, 10 query rows. [Checks](Qwen3-4B/checks.json), exact input and memberships (local archive).
- Qwen3-8B: 36 layers, 10 query rows. [Checks](Qwen3-8B/checks.json), exact input and memberships (local archive).
- Qwen3-14B: 40 layers, 10 query rows. [Checks](Qwen3-14B/checks.json), exact input and memberships (local archive).

## Raw results and limits

`source_groups_by_layer.csv`, `category_means_by_layer.csv`, `source_group_summary.csv`, and `category_summary.csv` preserve aggregates. Per-model CSVs retain every query/layer/group and visible source count. Individual-head attention, values and message norms use central ignored NPZ storage. The six metric-specific curve figures compare source totals and per-token averages.

`per_source_token_means_by_layer.csv` and `per_source_token_summary.csv` retain every individual source position, with all-query and visible-only denominators. `query_category_source_groups_by_layer.csv` and `query_category_source_summary.csv` instead select receiver/query categories, comparing newline/colon with all tokens, verbs, subject/object heads, adjectives, high-TF-IDF and formatting queries. Separate all-layer line plots are in `query_categories/`.

Attention probabilities and output-message magnitudes do not measure mutual information, token-removal effects, or a causal fraction of an output. Attention includes contextualized value vectors, so a source position can itself contain information from earlier tokens. This is a one-block direct-source accounting, not a decomposition of ultimate semantic origin across all residual/MLP paths. No attention-rollout or causal tracing claim is made.

Only one fixed prompt is evaluated. Model sizes and grammatical labels must not be generalized to all inputs from these curves. Existing GPU1 jobs are not stopped.

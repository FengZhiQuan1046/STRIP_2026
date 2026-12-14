# Attention sources of five the-token query positions

This preliminary experiment uses the same fixed 37-token ARC prompt and the same Qwen3-4B/8B/14B checkpoints. The exact token ID is 279, decoded as a leading space followed by the. The five occurrences are p4 in the question and p12/p19/p25/p31 in options A/B/C/D. They have identical static embeddings but different contextual representations and causal prefixes.

![Attention source summary](attention_source_summary.png)

![Output-message magnitude control](message_norm_source_summary.png)

![Category average per visible source token](attention_category_per_token_by_layer.png)

## Measurement

- Queries are five occurrences of the exact token [SP]the (ID 279): p4 in the question; p12/p19/p25/p31 in options A/B/C/D. Each occurrence is measured separately.
- X is attention layer index (0 = first). Y is attention probability mass (%) or output-message norm share (%) as named in the title. Every layer is plotted without smoothing.
- Seven source groups are disjoint: self (red), newline including ?[NL] (blue), colon (orange), other format (purple), first position Which (brown), other the positions (cyan), remaining lexical positions (green).
- The seven source-group curves sum to 100%; future sources have zero mass. Other the excludes the current query position. Category curves overlap and must not be summed.
- Category per-token means divide by the count of visible selected BPE source positions; absent categories remain missing. High TF-IDF uses the original keyword membership without score weighting.
- Attention averages normalized probabilities over heads. Message shares normalize ||W_o concat_h(A_h V_h)|| across source positions; cancellation prevents interpreting them as explained energy.
- The five static token IDs are identical but their contextual states and visible histories differ. Sources route contextualized values; no causal token-deletion claim is made.
- Cached A/V and matching checkpoint W_o are reused; no full-model inference or training occurs. Different token positions are not matched controls.

$a_{\ell qk}=H^{-1}\sum_h\widetilde A_{\ell hqk}$; group mass is $M(G)=\sum_{k\in G,k\le q}a_{\ell qk}$. Per-token means divide by the number of visible selected BPE positions. Empty categories are missing, not zero.

The message control uses $\|W_o\operatorname{concat}_h(A_{hqk}V_{hk})\|_2$, normalized across source positions. It omits bias and does not account for vector cancellation as additive energy.

## Mean source shares across layers

| Model | Query | Self attention | Other the attention | First-position attention | Self message norm share |
|---|---|---:|---:|---:|---:|
| Qwen3-4B | p04 [SP]the | 18.40% | 0.00% | 66.46% | 30.75% |
| Qwen3-4B | p12 [SP]the | 8.19% | 7.47% | 56.36% | 17.74% |
| Qwen3-4B | p19 [SP]the | 5.88% | 10.69% | 53.34% | 12.71% |
| Qwen3-4B | p25 [SP]the | 5.20% | 11.77% | 51.64% | 11.13% |
| Qwen3-4B | p31 [SP]the | 4.63% | 12.10% | 50.54% | 9.46% |
| Qwen3-8B | p04 [SP]the | 18.27% | 0.00% | 64.62% | 26.80% |
| Qwen3-8B | p12 [SP]the | 8.12% | 6.48% | 56.67% | 14.33% |
| Qwen3-8B | p19 [SP]the | 5.49% | 10.10% | 51.64% | 10.10% |
| Qwen3-8B | p25 [SP]the | 5.17% | 10.74% | 50.45% | 9.14% |
| Qwen3-8B | p31 [SP]the | 4.42% | 11.21% | 49.49% | 7.67% |
| Qwen3-14B | p04 [SP]the | 12.64% | 0.00% | 69.47% | 17.77% |
| Qwen3-14B | p12 [SP]the | 7.52% | 3.95% | 59.38% | 15.68% |
| Qwen3-14B | p19 [SP]the | 5.37% | 6.94% | 56.15% | 10.54% |
| Qwen3-14B | p25 [SP]the | 4.51% | 8.13% | 54.35% | 8.84% |
| Qwen3-14B | p31 [SP]the | 4.15% | 7.73% | 54.77% | 8.11% |

## Each query, every layer

Individual query plots are available in the local archive.

## Raw data and checks

[Source summary](source_summary.csv), [category summary](category_summary.csv), [every source-token mean](per_source_token_summary.csv). Per-model CSVs retain all query/layer/source and category values, counts, exact memberships and checkpoints. Central ignored NPZ holds derived arrays; original A/V arrays are referenced. A saved newline query is reconstructed using the same cached A/V and checkpoint W_o as a numerical reproduction control.

Category averages show question-only the, the four choice occurrences, and all five occurrences separately. First-position attention does not establish the semantic importance of Which. Direct source positions can contain information accumulated through earlier layers, so these diagnostics are not ultimate causal information fractions. Only one fixed prompt is tested; no pruning conclusion follows. Existing NLG jobs are not stopped.

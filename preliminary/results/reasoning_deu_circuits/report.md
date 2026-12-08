# Reasoning DEU circuits across Qwen3

**Status: analysis and semantic ratings are complete for all three models.**

Reference alignment: static Up-detector and Down-effector token coherence in NaNA Section 2.2 and Appendix E.2 is the primary semantic definition. The local-judge contextual ratings below are an exploratory extension. The strict lexical-emergence filter is a project-defined group hypothesis. [Reference-aligned protocol](../../nana_interpretability_protocol.md)

The experiment uses the STRIPv3 data pipeline from run_reasoning.py and calls get_rows, check_disjoint, and tokenize directly. The eight tasks are ARC-Challenge, ARC-Easy, BoolQ, OpenBookQA, PIQA, SIQA, WinoGrande, and HellaSwag. The experiment uses a fixed sample of 12 examples from each original train and evaluation split per task. Answer margin is the correct-option logit minus the log-sum-exp of the other options.

Screening covers all reduced-SVD directions in Q/K/V/O and MLP up/down projections across all layers. The calibration proxy combines detector activations and the projected answer-margin gradient. For each task, the calibration proxy and the co-variation of adjacent-layer detectors select a candidate path spanning the first through last layers. Paths may share members. Pairwise interventions are limited to shortlisted directions.

Causal refitting uses two candidates in the same projection per layer and tests two sources against two targets for each pair of adjacent layers. Dynamic programming selects paths using intervention effects on three training prompts. Held-out prompts are then used to evaluate each edge. Semantic ratings and random unassigned controls use the refitted paths.

Each candidate edge is tested on four held-out prompts. Under the exploratory edge criterion, the mean excess absolute detector perturbation over the control must exceed 1% of the baseline RMS, and the source must exceed the same-projection alternative on at least three prompts. The tables show how many edges pass and the length of the longest supported contiguous segment.

Causal token lists use mean pre-ablation minus post-ablation logits from the full model. For residual-output projections in scope, the raw results also include NaNA-style token lists generated via a direct LM-head projection. For the other projections, causal token lists reflect the intervening attention or gating operations. The same local Qwen3-4B judge applies a fixed High/Medium/Low rubric to the token lists. This exploratory proxy uses a different judge from the original experiment. The 4B evaluation uses the model family member that serves as the judge.

A strict lexical-emergence candidate must have a High rating on at least one side of the group, with zero High ratings on the same-size reference group and all individual causal token lists. In addition, the lower bound of the paired bootstrap interval for the excess held-out margin drop over the reference group must be positive. The functional interaction is measured separately by subtracting the sum of individual ablation margin drops from the group ablation margin drop.

## Qwen3-4B

Screened directions by projection: q_proj 92,160, k_proj 36,864, v_proj 36,864, o_proj 92,160, up_proj 92,160, down_proj 92,160.

Screened **442,368** directions. The union of the proposed paths contains **111** directions. Retaining only that union changes held-out accuracy from **77.1%** to **36.5%**, with KL **13.48**.

| Task | Group margin drop | Control | Strongest single DEU | Off-task margin drop | Edges passing | Longest supported segment (layers) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arcc | +2.5693 | +0.8073 | +1.1870 | +3.9342 | 30/35 | 12 |
| arce | +6.2490 | -0.0419 | +1.7363 | +3.0986 | 28/35 | 11 |
| boolq | +6.0479 | +0.3294 | +2.2686 | +3.3540 | 31/35 | 16 |
| obqa | +3.6726 | +0.1416 | +1.5388 | +3.7444 | 28/35 | 12 |
| piqa | +2.5675 | +0.7354 | +0.8815 | +4.2425 | 26/35 | 15 |
| siqa | +5.4953 | -0.4671 | +3.8650 | +3.7192 | 27/35 | 8 |
| winogrande | +1.8503 | +0.4801 | +1.4036 | +4.0934 | 30/35 | 12 |
| hellaswag | +1.7715 | +0.0428 | +0.6428 | +3.9282 | 28/35 | 8 |

The union of refitted paths contains **159** directions. Retaining only these directions yields accuracy **38.5%** and KL **13.69**.

| Causal refit | Group margin drop | Same-site alternative | Strongest single DEU | Excess over sum of single ablations | Off-task margin drop | Edges passing | Longest supported segment (layers) | Semantic rating +/− | High-rated individuals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| arcc | +3.3099 | +2.0935 | +1.1870 | -2.4572 | +3.6158 | 23/35 | 7 | High/Low | 3 |
| arce | +6.9314 | +1.6307 | +1.1690 | +3.2793 | +3.2695 | 22/35 | 4 | High/Low | 2 |
| boolq | +6.1814 | +3.9458 | +1.7614 | +0.3443 | +3.2983 | 23/35 | 6 | High/Low | 3 |
| obqa | +3.6149 | +3.3951 | +2.9834 | -5.8626 | +3.9258 | 24/35 | 7 | Medium/Low | 2 |
| piqa | +2.4447 | +2.3551 | +0.8815 | -1.0683 | +3.8974 | 18/35 | 4 | Medium/Medium | 2 |
| siqa | +5.2149 | +3.3182 | +3.8650 | -5.8230 | +3.4731 | 21/35 | 5 | Medium/High | 4 |
| winogrande | +1.5043 | -0.3786 | +1.4036 | -4.5653 | +4.5112 | 25/35 | 11 | High/Low | 3 |
| hellaswag | +1.4331 | +1.4165 | +0.6428 | -1.7013 | +3.9147 | 22/35 | 6 | Medium/Low | 5 |

[Causal refitting and raw interventions](Qwen3-4B/causal_refit.json)

Five control masks remove as many unassigned directions as there are directions in the path union. Median held-out KL across those masks is **0.01282**.

Candidates meeting the strict lexical-emergence criterion: **0/8**.
- arcc positive/negative semantic themes: ['Shared semantic theme: **Math/Text Formatting**', None].
- arce positive/negative semantic themes: ['The shared semantic theme of these tokens is: **Multiple Choice', None].
- boolq positive/negative semantic themes: ['Binary Opposition', None].
- siqa positive/negative semantic themes: [None, 'The shared semantic theme of these tokens is: **code syntax'].
- winogrande positive/negative semantic themes: ['Shared semantic theme: ANSWER OPTIONS', None].

[Per-task interventions and edges](Qwen3-4B/causal.json) · [Full rank inventory](Qwen3-4B/inventory.json) · [Full-depth candidate paths](Qwen3-4B/paths.json)
[Raw token lists and semantic ratings](Qwen3-4B/semantic_judge.json) · [Matched unassigned controls](Qwen3-4B/unassigned_matched.json)

## Qwen3-8B

Screened directions by projection: q_proj 147,456, k_proj 36,864, v_proj 36,864, o_proj 147,456, up_proj 147,456, down_proj 147,456.

Screened **663,552** directions. The union of the proposed paths contains **105** directions. Retaining only that union changes held-out accuracy from **80.2%** to **40.6%**, with KL **11.37**.

| Task | Group margin drop | Control | Strongest single DEU | Off-task margin drop | Edges passing | Longest supported segment (layers) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arcc | +2.8789 | -0.0057 | +3.4115 | +4.3734 | 26/35 | 10 |
| arce | +6.8948 | -0.1807 | +3.7389 | +4.0611 | 32/35 | 22 |
| boolq | +3.5078 | -0.0486 | +3.2565 | +3.9804 | 29/35 | 10 |
| obqa | +4.5390 | +1.5837 | +2.5416 | +4.4067 | 30/35 | 11 |
| piqa | +3.8320 | +2.0991 | +3.9648 | +4.3428 | 26/35 | 12 |
| siqa | +7.4549 | +1.0413 | +2.2996 | +3.7401 | 25/35 | 11 |
| winogrande | +1.4076 | +1.4487 | +2.3828 | +4.3822 | 25/35 | 12 |
| hellaswag | +2.2877 | +0.6048 | +0.8477 | +4.5382 | 31/35 | 14 |

The union of refitted paths contains **151** directions. Retaining only these directions yields accuracy **35.4%** and KL **13.66**.

| Causal refit | Group margin drop | Same-site alternative | Strongest single DEU | Excess over sum of single ablations | Off-task margin drop | Edges passing | Longest supported segment (layers) | Semantic rating +/− | High-rated individuals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| arcc | +3.0078 | +1.2227 | +3.4115 | -6.4637 | +4.2936 | 23/35 | 5 | Low/Low | 3 |
| arce | +8.1220 | +6.5286 | +3.3757 | +1.5475 | +3.9109 | 21/35 | 5 | Medium/Low | 6 |
| boolq | +3.9046 | +1.2943 | +3.2565 | -1.2094 | +4.2178 | 22/35 | 8 | High/Low | 5 |
| obqa | +4.6948 | +3.5131 | +2.5416 | -10.9898 | +4.1824 | 22/35 | 6 | Medium/Low | 6 |
| piqa | +3.7958 | +3.1888 | +3.9648 | -6.2333 | +4.2037 | 23/35 | 5 | Medium/Low | 3 |
| siqa | +7.1080 | +3.7684 | +2.1227 | -2.6589 | +3.8686 | 23/35 | 5 | Medium/Low | 7 |
| winogrande | +3.4115 | +2.9167 | +2.0651 | -5.7786 | +4.4799 | 21/35 | 4 | Medium/High | 5 |
| hellaswag | +1.8039 | +2.0254 | +0.8477 | -3.4910 | +4.5021 | 21/35 | 4 | High/Low | 4 |

[Causal refitting and raw interventions](Qwen3-8B/causal_refit.json)

Five control masks remove as many unassigned directions as there are directions in the path union. Median held-out KL across those masks is **0.004081**.

Candidates meeting the strict lexical-emergence criterion: **0/8**.
- boolq positive/negative semantic themes: ['Binary Opposition', None].
- winogrande positive/negative semantic themes: [None, 'Technical Terms'].
- hellaswag positive/negative semantic themes: ['The shared semantic theme of these tokens is: **Choices**', None].

[Per-task interventions and edges](Qwen3-8B/causal.json) · [Full rank inventory](Qwen3-8B/inventory.json) · [Full-depth candidate paths](Qwen3-8B/paths.json)
[Raw token lists and semantic ratings](Qwen3-8B/semantic_judge.json) · [Matched unassigned controls](Qwen3-8B/unassigned_matched.json)

## Qwen3-14B

Screened directions by projection: q_proj 204,800, k_proj 40,960, v_proj 40,960, o_proj 204,800, up_proj 204,800, down_proj 204,800.

Screened **901,120** directions. The union of the proposed paths contains **106** directions. Retaining only that union changes held-out accuracy from **80.2%** to **34.4%**, with KL **10.13**.

| Task | Group margin drop | Control | Strongest single DEU | Off-task margin drop | Edges passing | Longest supported segment (layers) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arcc | +3.7981 | -0.2969 | +1.3622 | +4.6733 | 34/39 | 21 |
| arce | +5.6331 | -0.2804 | +3.7560 | +4.1127 | 34/39 | 9 |
| boolq | +5.3978 | +0.8772 | +1.2873 | +4.0257 | 30/39 | 7 |
| obqa | +4.3793 | +0.1287 | +4.2728 | +4.2376 | 31/39 | 9 |
| piqa | +1.6208 | -0.0380 | +1.4538 | +4.8951 | 34/39 | 18 |
| siqa | +4.9248 | +0.2580 | +3.4424 | +4.2169 | 34/39 | 20 |
| winogrande | +3.5490 | -0.0372 | +3.7138 | +4.4979 | 30/39 | 13 |
| hellaswag | +1.2078 | +0.2564 | +0.5626 | +4.5832 | 34/39 | 17 |

The union of refitted paths contains **170** directions. Retaining only these directions yields accuracy **32.3%** and KL **7.955**.

| Causal refit | Group margin drop | Same-site alternative | Strongest single DEU | Excess over sum of single ablations | Off-task margin drop | Edges passing | Longest supported segment (layers) | Semantic rating +/− | High-rated individuals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| arcc | +3.6931 | -0.0560 | +1.2002 | -1.2903 | +4.5254 | 28/39 | 7 | Low/Low | 4 |
| arce | +6.6614 | +1.8253 | +3.7560 | -3.1245 | +4.4777 | 24/39 | 7 | Low/Medium | 5 |
| boolq | +5.5541 | +3.9156 | +1.2873 | +0.2554 | +3.8952 | 21/39 | 4 | Medium/Low | 1 |
| obqa | +4.3708 | +3.2318 | +4.2728 | -5.6831 | +4.2678 | 24/39 | 4 | Medium/Medium | 0 |
| piqa | +1.4377 | +2.0410 | +1.4538 | -3.2649 | +4.4858 | 25/39 | 7 | Medium/Low | 0 |
| siqa | +4.7162 | +4.0630 | +3.4424 | -6.6401 | +4.6241 | 26/39 | 6 | Low/Low | 1 |
| winogrande | +3.5660 | +2.2812 | +3.7138 | -9.5381 | +4.6216 | 24/39 | 6 | Low/Low | 3 |
| hellaswag | +1.3479 | +0.9868 | +0.5626 | -1.0824 | +4.6317 | 26/39 | 7 | Medium/Medium | 4 |

[Causal refitting and raw interventions](Qwen3-14B/causal_refit.json)

Five control masks remove as many unassigned directions as there are directions in the path union. Median held-out KL across those masks is **0.003684**.

Candidates meeting the strict lexical-emergence criterion: **0/8**.

[Per-task interventions and edges](Qwen3-14B/causal.json) · [Full rank inventory](Qwen3-14B/inventory.json) · [Full-depth candidate paths](Qwen3-14B/paths.json)
[Raw token lists and semantic ratings](Qwen3-14B/semantic_judge.json) · [Matched unassigned controls](Qwen3-14B/unassigned_matched.json)

[Cross-model causal effects](causal_effects.png) · [Machine-readable summary](summary.json)
[Refitted paths and projection types](path_modules.png)

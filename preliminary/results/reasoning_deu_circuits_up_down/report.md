# Reasoning DEU circuits across Qwen3 (MLP Up/Down only)

**Status: analysis and semantic ratings are complete for all three models.**

Reference alignment: static Up-detector and Down-effector token coherence in NaNA Section 2.2 and Appendix E.2 is the primary semantic definition. The local-judge contextual ratings below are an exploratory extension. The strict lexical-emergence filter is a project-defined group hypothesis. [Reference-aligned protocol](../../nana_interpretability_protocol.md)

The experiment uses the STRIPv3 data pipeline from run_reasoning.py and calls get_rows, check_disjoint, and tokenize directly. The eight tasks are ARC-Challenge, ARC-Easy, BoolQ, OpenBookQA, PIQA, SIQA, WinoGrande, and HellaSwag. The experiment uses a fixed sample of 12 examples from each original train and evaluation split per task. Answer margin is the correct-option logit minus the log-sum-exp of the other options.

Screening and ablation cover MLP up and down projections across all layers. Q/K/V/O and the MLP gate retain their original weights, including in retain-only tests. The calibration proxy combines detector activations and the projected answer-margin gradient. For each task, the calibration proxy and the co-variation of adjacent-layer detectors select a candidate path spanning the first through last layers. Paths may share members. Pairwise interventions are limited to shortlisted directions.

Causal refitting uses two candidates in the same projection per layer and tests two sources against two targets for each pair of adjacent layers. Dynamic programming selects paths using intervention effects on three training prompts. Held-out prompts are then used to evaluate each edge. Semantic ratings and random unassigned controls use the refitted paths.

Each candidate edge is tested on four held-out prompts. Under the exploratory edge criterion, the mean excess absolute detector perturbation over the control must exceed 1% of the baseline RMS, and the source must exceed the same-projection alternative on at least three prompts. The tables show how many edges pass and the length of the longest supported contiguous segment.

Causal token lists use mean pre-ablation minus post-ablation logits from the full model. For residual-output projections in scope, the raw results also include NaNA-style token lists generated via a direct LM-head projection. For the other projections, causal token lists reflect the intervening attention or gating operations. The same local Qwen3-4B judge applies a fixed High/Medium/Low rubric to the token lists. This exploratory proxy uses a different judge from the original experiment. The 4B evaluation uses the model family member that serves as the judge.

A strict lexical-emergence candidate must have a High rating on at least one side of the group, with zero High ratings on the same-size reference group and all individual causal token lists. In addition, the lower bound of the paired bootstrap interval for the excess held-out margin drop over the reference group must be positive. The functional interaction is measured separately by subtracting the sum of individual ablation margin drops from the group ablation margin drop.

## Qwen3-4B

Screened directions by projection: up_proj 92,160, down_proj 92,160.

Screened **184,320** directions. The union of the proposed paths contains **162** directions. Retaining only that union changes held-out accuracy from **77.1%** to **28.1%**, with KL **15.1**.

| Task | Group margin drop | Control | Strongest single DEU | Off-task margin drop | Edges passing | Longest supported segment (layers) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arcc | +3.1548 | +0.0470 | +2.7693 | +3.8791 | 22/35 | 5 |
| arce | +6.3025 | -0.7925 | +4.0260 | +3.1379 | 24/35 | 7 |
| boolq | +5.8893 | +0.4662 | +2.3981 | +3.4277 | 27/35 | 13 |
| obqa | +3.3456 | +0.5018 | +2.9491 | +3.4609 | 24/35 | 7 |
| piqa | +2.3568 | +0.6833 | +2.4062 | +3.3081 | 26/35 | 7 |
| siqa | +5.1694 | +0.0462 | +3.8650 | +3.4987 | 24/35 | 7 |
| winogrande | +1.1045 | +0.0462 | +1.1198 | +4.0753 | 20/35 | 8 |
| hellaswag | +1.3166 | +0.2260 | +0.6428 | +1.7560 | 18/35 | 6 |

The union of refitted paths contains **165** directions. Retaining only these directions yields accuracy **30.2%** and KL **16.71**.

| Causal refit | Group margin drop | Same-site alternative | Strongest single DEU | Excess over sum of single ablations | Off-task margin drop | Edges passing | Longest supported segment (layers) | Semantic rating +/− | High-rated individuals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| arcc | +2.9771 | +1.3139 | +2.7693 | -2.3649 | +3.7235 | 24/35 | 8 | Medium/Low | 5 |
| arce | +6.5568 | +0.9738 | +4.0260 | +1.3498 | +3.1837 | 23/35 | 7 | High/Low | 3 |
| boolq | +5.4541 | +2.2115 | +2.3981 | +2.0559 | +3.5045 | 27/35 | 8 | Medium/Medium | 3 |
| obqa | +3.0594 | +0.7455 | +2.9834 | -4.2755 | +3.6634 | 25/35 | 7 | High/Low | 2 |
| piqa | +2.2622 | +0.6074 | +2.4062 | -0.9514 | +2.8930 | 27/35 | 9 | Low/Low | 0 |
| siqa | +5.3590 | +1.7397 | +3.8650 | -1.6601 | +3.0990 | 24/35 | 6 | Medium/Low | 4 |
| winogrande | +1.3097 | -0.3021 | +1.1198 | -1.9826 | +4.2856 | 27/35 | 14 | Medium/Low | 4 |
| hellaswag | +0.4205 | +0.0441 | +0.6428 | -0.6162 | +1.9733 | 25/35 | 9 | Medium/Low | 10 |

[Causal refitting and raw interventions](Qwen3-4B/causal_refit.json)

Five control masks remove as many unassigned directions as there are directions in the path union. Median held-out KL across those masks is **0.01991**.

Candidates meeting the strict lexical-emergence criterion: **0/8**.
- arce positive/negative semantic themes: ['The shared semantic theme of these tokens is: **Multiple Choice', None].
- obqa positive/negative semantic themes: ['Semantic Theme: Multiple Choice', None].

[Per-task interventions and edges](Qwen3-4B/causal.json) · [Full rank inventory](Qwen3-4B/inventory.json) · [Full-depth candidate paths](Qwen3-4B/paths.json)
[Raw token lists and semantic ratings](Qwen3-4B/semantic_judge.json) · [Matched unassigned controls](Qwen3-4B/unassigned_matched.json)

## Qwen3-8B

Screened directions by projection: up_proj 147,456, down_proj 147,456.

Screened **294,912** directions. The union of the proposed paths contains **143** directions. Retaining only that union changes held-out accuracy from **80.2%** to **41.7%**, with KL **14.69**.

| Task | Group margin drop | Control | Strongest single DEU | Off-task margin drop | Edges passing | Longest supported segment (layers) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arcc | +3.4176 | +1.0939 | +3.4115 | +4.4013 | 25/35 | 7 |
| arce | +6.7406 | +0.3736 | +6.2267 | +3.6502 | 28/35 | 11 |
| boolq | +3.7526 | -0.3984 | +3.2565 | +4.0446 | 28/35 | 11 |
| obqa | +4.4361 | +0.9929 | +5.0351 | +4.0376 | 22/35 | 7 |
| piqa | +3.3893 | -0.3834 | +3.9648 | +4.2713 | 23/35 | 8 |
| siqa | +4.9457 | +0.0761 | +2.2996 | +2.6023 | 26/35 | 12 |
| winogrande | +2.2839 | +0.9676 | +2.3828 | +4.3957 | 31/35 | 13 |
| hellaswag | +2.2605 | +0.3161 | +2.0135 | +4.3306 | 25/35 | 9 |

The union of refitted paths contains **147** directions. Retaining only these directions yields accuracy **40.6%** and KL **13.67**.

| Causal refit | Group margin drop | Same-site alternative | Strongest single DEU | Excess over sum of single ablations | Off-task margin drop | Edges passing | Longest supported segment (layers) | Semantic rating +/− | High-rated individuals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| arcc | +3.5801 | +2.2838 | +3.4115 | -0.6002 | +4.4025 | 28/35 | 7 | Low/Low | 5 |
| arce | +7.1278 | +5.1299 | +6.2267 | -3.0857 | +3.8676 | 27/35 | 6 | Medium/Low | 7 |
| boolq | +4.1497 | +0.9245 | +3.2565 | -2.4578 | +4.2041 | 26/35 | 6 | Medium/Low | 8 |
| obqa | +4.1485 | +3.5000 | +5.0351 | -6.8489 | +4.0192 | 24/35 | 6 | Medium/Low | 5 |
| piqa | +3.5419 | +2.6810 | +3.9648 | -4.4325 | +4.3820 | 26/35 | 7 | Medium/Low | 3 |
| siqa | +6.1565 | +2.3920 | +2.1227 | +5.4900 | +2.1390 | 27/35 | 12 | Low/Low | 3 |
| winogrande | +2.3962 | +1.9036 | +2.3828 | -0.3645 | +4.2925 | 25/35 | 8 | Low/Low | 2 |
| hellaswag | +2.3778 | +1.1564 | +2.0135 | -0.4442 | +4.3501 | 23/35 | 6 | Medium/Low | 4 |

[Causal refitting and raw interventions](Qwen3-8B/causal_refit.json)

Five control masks remove as many unassigned directions as there are directions in the path union. Median held-out KL across those masks is **0.006573**.

Candidates meeting the strict lexical-emergence criterion: **0/8**.

[Per-task interventions and edges](Qwen3-8B/causal.json) · [Full rank inventory](Qwen3-8B/inventory.json) · [Full-depth candidate paths](Qwen3-8B/paths.json)
[Raw token lists and semantic ratings](Qwen3-8B/semantic_judge.json) · [Matched unassigned controls](Qwen3-8B/unassigned_matched.json)

## Qwen3-14B

Screened directions by projection: up_proj 204,800, down_proj 204,800.

Screened **409,600** directions. The union of the proposed paths contains **147** directions. Retaining only that union changes held-out accuracy from **80.2%** to **34.4%**, with KL **16.27**.

| Task | Group margin drop | Control | Strongest single DEU | Off-task margin drop | Edges passing | Longest supported segment (layers) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| arcc | +4.7419 | -0.0903 | +2.7656 | +4.1200 | 26/39 | 7 |
| arce | +5.7721 | +0.2126 | +3.7560 | +4.1433 | 26/39 | 7 |
| boolq | +3.9515 | +0.8646 | +2.2023 | +4.4659 | 29/39 | 9 |
| obqa | +4.3266 | +0.0288 | +4.2728 | +4.2174 | 31/39 | 12 |
| piqa | +3.5978 | -0.6045 | +2.1818 | +4.2953 | 29/39 | 10 |
| siqa | +4.9798 | +0.0551 | +3.4424 | +4.2546 | 29/39 | 11 |
| winogrande | +3.5407 | -0.1670 | +3.7138 | +4.5654 | 30/39 | 11 |
| hellaswag | +1.1332 | +0.1558 | +0.5626 | +4.5836 | 30/39 | 9 |

The union of refitted paths contains **167** directions. Retaining only these directions yields accuracy **38.5%** and KL **17.44**.

| Causal refit | Group margin drop | Same-site alternative | Strongest single DEU | Excess over sum of single ablations | Off-task margin drop | Edges passing | Longest supported segment (layers) | Semantic rating +/− | High-rated individuals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| arcc | +4.7259 | +0.7502 | +2.7656 | +2.2418 | +4.1285 | 27/39 | 6 | Low/Low | 1 |
| arce | +6.7833 | -0.8608 | +3.7560 | +0.8842 | +4.4834 | 26/39 | 5 | Low/Medium | 4 |
| boolq | +5.7476 | +1.8487 | +2.2023 | +0.3146 | +4.2176 | 25/39 | 6 | Medium/Low | 2 |
| obqa | +4.3027 | +0.4680 | +4.2728 | -3.8785 | +4.2232 | 30/39 | 11 | Medium/Low | 2 |
| piqa | +3.3980 | +0.2025 | +2.1818 | -1.2522 | +4.2217 | 28/39 | 6 | Low/Low | 4 |
| siqa | +4.7243 | +1.0267 | +3.4424 | -1.3706 | +4.6188 | 30/39 | 9 | Low/Low | 2 |
| winogrande | +3.6380 | +0.6224 | +3.7138 | -0.7032 | +4.3204 | 29/39 | 7 | Low/Medium | 2 |
| hellaswag | +1.2227 | -0.1212 | +0.5626 | +0.6988 | +4.5992 | 30/39 | 9 | Medium/Low | 2 |

[Causal refitting and raw interventions](Qwen3-14B/causal_refit.json)

Five control masks remove as many unassigned directions as there are directions in the path union. Median held-out KL across those masks is **0.005146**.

Candidates meeting the strict lexical-emergence criterion: **0/8**.

[Per-task interventions and edges](Qwen3-14B/causal.json) · [Full rank inventory](Qwen3-14B/inventory.json) · [Full-depth candidate paths](Qwen3-14B/paths.json)
[Raw token lists and semantic ratings](Qwen3-14B/semantic_judge.json) · [Matched unassigned controls](Qwen3-14B/unassigned_matched.json)

[Cross-model causal effects](causal_effects.png) · [Machine-readable summary](summary.json)
[Refitted paths and projection types](path_modules.png)

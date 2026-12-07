# Qwen3 DEU pruning follow-up

The evaluation covers subject–verb agreement, factual recall, single-digit addition, and prose completion. Each task contains eight examples, each tested with a short and a longer prefix. Mask selection holds out one task at a time. The pool contains 12 DEUs from the earlier pilot and 12 newly sampled DEUs. Results apply to these candidates, prompts, and rank budgets.

## Practical findings

Use all-position single-ablation KL across several tasks to identify high-risk directions, then allocate the pruning budget among the other directions. Paired random masks measure how much this protection reduces tail losses. The comparison between one-shot and recomputed greedy selection measures gains over the stronger baseline.

Compare detector energy and singular-value ranking at the same rank in the physical low-rank benchmark. The latency measurements cover replacement of three layers.

## Qwen3-4B

- Cross-task Spearman correlations for single-removal rankings are 0.95, 0.95, 0.81, 0.95. The four protected directions selected across tasks overlap the test-task top four by [3, 4, 3, 3]. After excluding the high-risk directions selected on other tasks, correlations are 0.91, 0.92, 0.67, 0.92.
- Across 66 paired removals, the absolute departure from the sum of the single-removal KL values has median 0.0007529 and maximum 0.103. The median absolute paired-removal margin interaction is 0.01392.
- Median relative MLP output perturbations one, two, four, and eight layers downstream are 0.0168, 0.0181, 0.0133, 0.0177.
- Patch-back reduces the mean absolute margin error for 5/10 candidates. The median improvement is +0.0002441.
- Interaction signs agree in 50% of last-position versus all-position comparisons and 60% of short versus long comparisons.
- Absolute ΔHHI has a Spearman correlation with held-out KL of +0.71 for detector scores and +0.54 for joint contributions.
- After rotating a nearly degenerate pair, the maximum per-prompt KL difference is 0.00577 for one direction and 0.000265 for the two-dimensional subspace.
- The maximum per-prompt KL differences for repeating BF16, swapping batch slots, and switching to FP32 are 0, 0, and 0.11.

| DEUs removed | Strategy | Mean held-out KL | Worst-task KL |
| ---: | --- | ---: | ---: |
| 4 | one_shot | 0.000621944 | 0.00112991 |
| 4 | protected_static | 0.000621944 | 0.00112991 |
| 4 | random | 0.0258988 | 0.0477757 |
| 4 | recomputed_greedy | 0.000651054 | 0.00126375 |
| 4 | protected_local | 0.000597565 | 0.00126375 |
| 8 | one_shot | 0.000990112 | 0.00222555 |
| 8 | protected_static | 0.000990112 | 0.00222555 |
| 8 | random | 0.167936 | 0.631493 |
| 8 | recomputed_greedy | 0.000953676 | 0.00222555 |
| 8 | protected_local | 0.00104848 | 0.00222555 |

| DEUs removed | P90 KL without protection | P90 KL with protection | Better / worse / unchanged |
| ---: | ---: | ---: | ---: |
| 4 | 0.15951 | 0.0069279 | 19 / 0 / 29 |
| 8 | 0.53292 | 0.026582 | 35 / 0 / 13 |

Paired masks use the same random ordering. The protected arm skips four high-risk directions identified on the other three tasks.

| Physical low-rank method | Rank retained | Held-out KL | Prefill ms | Decode ms | Peak GPU memory MiB | Evaluated weights MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 100% | 0 | 15.87 | 14.94 | 7792.9 | 142.5 |
| random | 25% | 0.19955 | 15.90 | 14.93 | 7695.7 | 45.0 |
| singular | 25% | 0.11924 | 15.90 | 15.00 | 7696.6 | 45.0 |
| detector_energy | 25% | 0.11619 | 15.83 | 15.05 | 7695.4 | 45.0 |
| random | 50% | 0.18233 | 15.92 | 15.01 | 7741.2 | 90.0 |
| singular | 50% | 0.081556 | 15.96 | 14.98 | 7740.4 | 90.0 |
| detector_energy | 50% | 0.077917 | 15.92 | 14.93 | 7740.2 | 90.0 |

[Per-trial strategies and masks](Qwen3-4B/strategy.json) · [Four-condition experiment labels](Qwen3-4B/causal_positions.json) · [Raw near-degenerate rotation results](Qwen3-4B/rotation.json)

## Qwen3-8B

- Cross-task Spearman correlations for single-removal rankings are 0.89, 0.80, 0.83, 0.92. The four protected directions selected across tasks overlap the test-task top four by [3, 3, 3, 3]. After excluding the high-risk directions selected on other tasks, correlations are 0.82, 0.72, 0.74, 0.89.
- Across 66 paired removals, the absolute departure from the sum of the single-removal KL values has median 0.0005437 and maximum 0.005213. The median absolute paired-removal margin interaction is 0.008423.
- Median relative MLP output perturbations one, two, four, and eight layers downstream are 0.00725, 0.013, 0.0093, 0.0178.
- Patch-back reduces the mean absolute margin error for 6/10 candidates. The median improvement is +0.001465.
- Interaction signs agree in 60% of last-position versus all-position comparisons and 60% of short versus long comparisons.
- Absolute ΔHHI has a Spearman correlation with held-out KL of +0.60 for detector scores and +0.54 for joint contributions.
- After rotating a nearly degenerate pair, the maximum per-prompt KL difference is 0.0045 for one direction and 3.67e-05 for the two-dimensional subspace.
- The maximum per-prompt KL differences for repeating BF16, swapping batch slots, and switching to FP32 are 0, 0, and 0.00711.

| DEUs removed | Strategy | Mean held-out KL | Worst-task KL |
| ---: | --- | ---: | ---: |
| 4 | one_shot | 0.000468468 | 0.000633279 |
| 4 | protected_static | 0.000468468 | 0.000633279 |
| 4 | random | 0.132415 | 0.521646 |
| 4 | recomputed_greedy | 0.000461371 | 0.000633279 |
| 4 | protected_local | 0.000461371 | 0.000633279 |
| 8 | one_shot | 0.000866752 | 0.00136984 |
| 8 | protected_static | 0.000866752 | 0.00136984 |
| 8 | random | 0.147027 | 0.511669 |
| 8 | recomputed_greedy | 0.000818875 | 0.00129991 |
| 8 | protected_local | 0.000779823 | 0.00115945 |

| DEUs removed | P90 KL without protection | P90 KL with protection | Better / worse / unchanged |
| ---: | ---: | ---: | ---: |
| 4 | 0.0067502 | 0.001762 | 23 / 2 / 23 |
| 8 | 0.50595 | 0.0027812 | 38 / 3 / 7 |

Paired masks use the same random ordering. The protected arm skips four high-risk directions identified on the other three tasks.

| Physical low-rank method | Rank retained | Held-out KL | Prefill ms | Decode ms | Peak GPU memory MiB | Evaluated weights MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 100% | 0 | 23.02 | 17.10 | 15750.1 | 288.0 |
| random | 25% | 0.43813 | 22.74 | 16.98 | 15558.4 | 96.0 |
| singular | 25% | 0.24495 | 22.72 | 16.97 | 15559.2 | 96.0 |
| detector_energy | 25% | 0.32057 | 22.71 | 16.90 | 15558.4 | 96.0 |
| random | 50% | 0.16136 | 22.80 | 16.98 | 15654.5 | 192.0 |
| singular | 50% | 0.11751 | 22.84 | 16.98 | 15654.8 | 192.0 |
| detector_energy | 50% | 0.11743 | 22.82 | 17.00 | 15654.8 | 192.0 |

[Per-trial strategies and masks](Qwen3-8B/strategy.json) · [Four-condition experiment labels](Qwen3-8B/causal_positions.json) · [Raw near-degenerate rotation results](Qwen3-8B/rotation.json)

## Qwen3-14B

- Cross-task Spearman correlations for single-removal rankings are 0.85, 0.65, 0.76, 0.86. The four protected directions selected across tasks overlap the test-task top four by [3, 3, 1, 3]. After excluding the high-risk directions selected on other tasks, correlations are 0.79, 0.53, 0.76, 0.78.
- Across 66 paired removals, the absolute departure from the sum of the single-removal KL values has median 0.0003248 and maximum 0.003869. The median absolute paired-removal margin interaction is 0.01289.
- Median relative MLP output perturbations one, two, four, and eight layers downstream are 0.00809, 0.00945, 0.011, 0.0139.
- Patch-back reduces the mean absolute margin error for 4/10 candidates. The median improvement is -0.002045.
- Interaction signs agree in 80% of last-position versus all-position comparisons and 50% of short versus long comparisons.
- Absolute ΔHHI has a Spearman correlation with held-out KL of +0.60 for detector scores and +0.60 for joint contributions.
- After rotating a nearly degenerate pair, the maximum per-prompt KL difference is 0.000633 for one direction and 0 for the two-dimensional subspace.
- The maximum per-prompt KL differences for repeating BF16, swapping batch slots, and switching to FP32 are 0, 0, and 0.00314.

| DEUs removed | Strategy | Mean held-out KL | Worst-task KL |
| ---: | --- | ---: | ---: |
| 4 | one_shot | 0.000298944 | 0.000436907 |
| 4 | protected_static | 0.000298944 | 0.000436907 |
| 4 | random | 0.118017 | 0.46957 |
| 4 | recomputed_greedy | 0.00027491 | 0.000435767 |
| 4 | protected_local | 0.00027491 | 0.000435767 |
| 8 | one_shot | 0.000355342 | 0.000563123 |
| 8 | protected_static | 0.000357452 | 0.000563123 |
| 8 | random | 0.120523 | 0.477667 |
| 8 | recomputed_greedy | 0.0003237 | 0.000563123 |
| 8 | protected_local | 0.0003237 | 0.000563123 |

| DEUs removed | P90 KL without protection | P90 KL with protection | Better / worse / unchanged |
| ---: | ---: | ---: | ---: |
| 4 | 0.0024998 | 0.0011056 | 18 / 4 / 26 |
| 8 | 0.46438 | 0.0015854 | 33 / 1 / 14 |

Paired masks use the same random ordering. The protected arm skips four high-risk directions identified on the other three tasks.

| Physical low-rank method | Rank retained | Held-out KL | Prefill ms | Decode ms | Peak GPU memory MiB | Evaluated weights MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 100% | 0 | 35.64 | 27.15 | 28307.2 | 510.0 |
| random | 25% | 0.19439 | 35.46 | 26.91 | 27962.0 | 165.0 |
| singular | 25% | 0.09098 | 35.50 | 26.92 | 27961.3 | 165.0 |
| detector_energy | 25% | 0.087677 | 35.31 | 26.94 | 27962.0 | 165.0 |
| random | 50% | 0.1179 | 35.44 | 27.06 | 28126.3 | 330.0 |
| singular | 50% | 0.073667 | 35.47 | 27.08 | 28126.9 | 330.0 |
| detector_energy | 50% | 0.057 | 35.41 | 27.04 | 28126.3 | 330.0 |

[Per-trial strategies and masks](Qwen3-14B/strategy.json) · [Four-condition experiment labels](Qwen3-14B/causal_positions.json) · [Raw near-degenerate rotation results](Qwen3-14B/rotation.json)

## Concentration check on the larger pilot

The preceding concentration correlations use the smaller multi-task sample. The table below uses the original adjacent-layer pilot and reports the median across layers of the within-layer Spearman correlation between mean held-out absolute ΔHHI and output KL.

| Model | Interventions | Detector ΔHHI | Joint ΔHHI |
| --- | ---: | ---: | ---: |
| Qwen3-14B | 1248 | +0.054 | +0.000 |
| Qwen3-4B | 1120 | +0.103 | +0.140 |
| Qwen3-8B | 1120 | +0.099 | +0.116 |

[Original pilot concentration check](pilot_concentration_check.json)

[Cross-task strategy comparison](strategy.png)
[Pruning diagnostics](diagnostics.png)
[Machine-readable summary](summary.json)
[Tail loss with high-risk protection](risk_protection.png)

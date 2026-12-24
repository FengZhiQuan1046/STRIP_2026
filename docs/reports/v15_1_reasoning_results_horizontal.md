# V15.1 reasoning results with GISP baselines

Snapshot: 2026-12-21T01:56:17+08:00 (Asia/Taipei).

## INT1

| Method | Backbone | Target | ARC-C | ARC-E | BoolQ | HellaSwag | OBQA | PIQA | SIQA | Winogrande | Average | Available |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GISP baseline | Qwen3-4B | 20% | 42.49 | 67.21 | **82.48** | 53.88 | 33.00 | 68.12 | 44.37 | 62.67 | 56.78 | 8/8 |
| GISP baseline | Qwen3-4B | 30% | 33.02 | 52.53 | **74.77** | 43.27 | 30.00 | 63.17 | 39.36 | 59.83 | 49.49 | 8/8 |
| GISP baseline | Qwen3-4B | 40% | **26.11** | **42.21** | **64.95** | **34.31** | 26.60 | 59.85 | 37.21 | 52.17 | 42.93 | 8/8 |
| GISP baseline | Qwen3-4B | 50% | **24.23** | **34.13** | 54.19 | 29.14 | 28.00 | 54.90 | 35.11 | 51.46 | 38.89 | 8/8 |
| V15.1 INT1 | Qwen3-4B | 20% | **46.84** | **75.04** | 79.85 | **61.96** | — | — | — | — | — | 4/8 |
| V15.1 INT1 | Qwen3-4B | 30% | **40.87** | **66.96** | 63.70 | **50.57** | — | — | — | — | — | 4/8 |
| V15.1 INT1 | Qwen3-4B | 40% | 20.48 | 32.03 | 38.35 | 27.90 | — | — | — | — | — | 4/8 |
| V15.1 INT1 | Qwen3-4B | 50% | 23.72 | 25.72 | **61.87** | — | — | — | — | — | — | 3/8 |

<!-- paper-table-image -->
![V15.1 INT1 — Reasoning Results](../../logs/summaries/reasoning_tables/figures/v15_1_int1_reasoning.png)

[PDF](../../logs/summaries/reasoning_tables/figures/v15_1_int1_reasoning.pdf) · [SVG](../../logs/summaries/reasoning_tables/figures/v15_1_int1_reasoning.svg)
<!-- /paper-table-image -->












## INT2

| Method | Backbone | Target | ARC-C | ARC-E | BoolQ | HellaSwag | OBQA | PIQA | SIQA | Winogrande | Average | Available |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GISP baseline | Qwen3-4B | 20% | 42.49 | 67.21 | **82.48** | 53.88 | 33.00 | 68.12 | 44.37 | **62.67** | 56.78 | 8/8 |
| GISP baseline | Qwen3-4B | 30% | 33.02 | 52.53 | **74.77** | 43.27 | 30.00 | 63.17 | 39.36 | **59.83** | 49.49 | 8/8 |
| GISP baseline | Qwen3-4B | 40% | 26.11 | 42.21 | **64.95** | 34.31 | 26.60 | 59.85 | **37.21** | **52.17** | 42.93 | 8/8 |
| GISP baseline | Qwen3-4B | 50% | 24.23 | 34.13 | 54.19 | 29.14 | **28.00** | 54.90 | **35.11** | 51.46 | 38.89 | 8/8 |
| V15.1 INT2 | Qwen3-4B | 20% | **44.80** | **72.01** | 76.91 | **61.82** | **37.20** | **73.07** | **46.37** | 58.72 | **58.86** | 8/8 |
| V15.1 INT2 | Qwen3-4B | 30% | **37.20** | **58.00** | 62.54 | **56.24** | **34.20** | **70.08** | **40.58** | 56.43 | **51.91** | 8/8 |
| V15.1 INT2 | Qwen3-4B | 40% | **30.55** | **50.38** | 53.91 | **47.33** | **30.00** | **66.27** | 37.15 | 51.85 | **45.93** | 8/8 |
| V15.1 INT2 | Qwen3-4B | 50% | **25.34** | **36.99** | **54.71** | **33.12** | 25.60 | **59.41** | 33.01 | **52.72** | **40.11** | 8/8 |

<!-- paper-table-image -->
![V15.1 INT2 — Reasoning Results](../../logs/summaries/reasoning_tables/figures/v15_1_int2_reasoning.png)

[PDF](../../logs/summaries/reasoning_tables/figures/v15_1_int2_reasoning.pdf) · [SVG](../../logs/summaries/reasoning_tables/figures/v15_1_int2_reasoning.svg)
<!-- /paper-table-image -->












## INT0 (Zero)

| Method | Backbone | Target | ARC-C | ARC-E | BoolQ | HellaSwag | OBQA | PIQA | SIQA | Winogrande | Average | Available |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GISP baseline | Qwen3-4B | 20% | 42.49 | 67.21 | **82.48** | 53.88 | 33.00 | 68.12 | 44.37 | **62.67** | 56.78 | 8/8 |
| GISP baseline | Qwen3-4B | 30% | 33.02 | 52.53 | **74.77** | 43.27 | 30.00 | 63.17 | 39.36 | **59.83** | 49.49 | 8/8 |
| GISP baseline | Qwen3-4B | 40% | 26.11 | 42.21 | **64.95** | 34.31 | 26.60 | 59.85 | 37.21 | 52.17 | **42.93** | 8/8 |
| GISP baseline | Qwen3-4B | 50% | **24.23** | **34.13** | **54.19** | **29.14** | **28.00** | 54.90 | **35.11** | 51.46 | **38.89** | 8/8 |
| V15.1 INT0 (Zero) | Qwen3-4B | 20% | **45.56** | **71.51** | 72.26 | **61.31** | **38.60** | **73.07** | **45.85** | 62.27 | **58.81** | 8/8 |
| V15.1 INT0 (Zero) | Qwen3-4B | 30% | **38.40** | **61.45** | 51.44 | **50.80** | **32.20** | **70.08** | **41.91** | 55.17 | **50.18** | 8/8 |
| V15.1 INT0 (Zero) | Qwen3-4B | 40% | **27.65** | **46.21** | 39.27 | **37.86** | **27.00** | **63.55** | **39.71** | **52.96** | 41.78 | 8/8 |
| V15.1 INT0 (Zero) | Qwen3-4B | 50% | 22.61 | 32.79 | 40.52 | 28.97 | 25.60 | **57.34** | **35.11** | **51.78** | 36.84 | 8/8 |

<!-- paper-table-image -->
![V15.1 INT0 (Zero) — Reasoning Results](../../logs/summaries/reasoning_tables/figures/v15_1_int0_reasoning.png)

[PDF](../../logs/summaries/reasoning_tables/figures/v15_1_int0_reasoning.pdf) · [SVG](../../logs/summaries/reasoning_tables/figures/v15_1_int0_reasoning.svg)
<!-- /paper-table-image -->












Scores are percentages. Use `acc_norm` when available and `acc` otherwise, matching the CSV lm-eval metric policy. ARC-C, ARC-E, HellaSwag, OBQA and PIQA use `acc_norm`; BoolQ, SIQA and Winogrande use `acc`.

GISP baseline values come from the completed local Qwen/Qwen3-4B pruning reproduction `GISP_pruning_qwen3_4b_gpu1_20261221_024109`, using its saved per-task metrics.

GISP and project runs use Qwen/Qwen3-4B.

Targets describe different budgets: INT1/INT2 use whole-model registered storage saving; INT0 (Zero) uses the selected fraction of all model weights; GISP uses the decoder sparsity threshold of its original pruning trajectory. Equal target labels do not establish equal parameter removal or storage. GISP and INT0 zero-mask tensors remain stored in dense BF16.

Average is the unweighted mean of all eight task scores, recomputed before rounding. It is left blank unless all eight results exist. `—` means unavailable, never zero. A completed target-task evaluation is included even if that model is still undergoing transfer evaluation.

Each V15.1 task cell uses only `model.datasets[model.task]`; all cross-dataset evaluations are excluded. Available results retain their existing snapshot. INT0 uses the parameter-fraction-matched Zero experiment. No V15.2–V15.5 rows are included.

Sources:

- [logs/summaries/stripv15_1/Qwen3-4B/v15_1_qwen3_4b_gpu1_20261219_1358/status.json](../../logs/summaries/stripv15_1/Qwen3-4B/v15_1_qwen3_4b_gpu1_20261219_1358/status.json)
- [logs/summaries/stripv15_1_1bit/Qwen3-4B/v15_1_1bit_qwen3_4b_gpu1_20261220_152510/status.json](../../logs/summaries/stripv15_1_1bit/Qwen3-4B/v15_1_1bit_qwen3_4b_gpu1_20261220_152510/status.json)
- [logs/summaries/stripv15_1_zero/Qwen3-4B/v15_1_zero_fraction_qwen3_4b_gpu0_20261220_155047/status.json](../../logs/summaries/stripv15_1_zero/Qwen3-4B/v15_1_zero_fraction_qwen3_4b_gpu0_20261220_155047/status.json)


<!-- local-gisp-baselines -->
GISP baseline update: 2026-12-24T15:35:46+08:00. Other method score cells retain their existing snapshot.

GISP baseline sources:

- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/arcc/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/arcc/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/arce/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/arce/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/boolq/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/boolq/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/hellaswag/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/hellaswag/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/obqa/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/obqa/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/piqa/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/piqa/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/siqa/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/siqa/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/winogrande/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.2/winogrande/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/arcc/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/arcc/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/arce/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/arce/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/boolq/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/boolq/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/hellaswag/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/hellaswag/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/obqa/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/obqa/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/piqa/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/piqa/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/siqa/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/siqa/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/winogrande/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.3/winogrande/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/arcc/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/arcc/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/arce/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/arce/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/boolq/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/boolq/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/hellaswag/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/hellaswag/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/obqa/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/obqa/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/piqa/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/piqa/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/siqa/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/siqa/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/winogrande/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.4/winogrande/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/arcc/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/arcc/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/arce/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/arce/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/boolq/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/boolq/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/hellaswag/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/hellaswag/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/obqa/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/obqa/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/piqa/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/piqa/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/siqa/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/siqa/metrics.json)
- [outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/winogrande/metrics.json](../../outputs/baselines/GISP_pruning/Qwen3-4B/GISP_pruning_qwen3_4b_gpu1_20261221_024109/pruned_0.5/winogrande/metrics.json)
<!-- /local-gisp-baselines -->

# V15.0 reasoning results with GISP baselines

Snapshot: 2026-12-21T01:56:17+08:00 (Asia/Taipei).

| Method | Backbone | Target | ARC-C | ARC-E | BoolQ | HellaSwag | OBQA | PIQA | SIQA | Winogrande | Average | Available |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GISP baseline | Qwen3-4B | 20% | **42.49** | **67.21** | **82.48** | 53.88 | 33.00 | 68.12 | **44.37** | **62.67** | **56.78** | 8/8 |
| GISP baseline | Qwen3-4B | 30% | **33.02** | **52.53** | **74.77** | **43.27** | **30.00** | **63.17** | **39.36** | **59.83** | **49.49** | 8/8 |
| GISP baseline | Qwen3-4B | 40% | **26.11** | **42.21** | **64.95** | **34.31** | **26.60** | **59.85** | **37.21** | **52.17** | **42.93** | 8/8 |
| GISP baseline | Qwen3-4B | 50% | **24.23** | **34.13** | **54.19** | **29.14** | **28.00** | **54.90** | **35.11** | **51.46** | **38.89** | 8/8 |
| V15.0 INT2 | Qwen3-4B | 20% | 38.99 | 60.65 | 75.54 | **58.32** | **33.80** | **70.62** | 43.14 | 56.99 | 54.75 | 8/8 |
| V15.0 INT2 | Qwen3-4B | 30% | 27.22 | 45.54 | 49.17 | 41.53 | 28.20 | 63.11 | 34.44 | 52.49 | 42.71 | 8/8 |
| V15.0 INT2 | Qwen3-4B | 40% | 23.38 | 33.96 | 37.92 | 29.17 | 25.60 | 53.92 | 33.67 | 48.62 | 35.78 | 8/8 |
| V15.0 INT2 | Qwen3-4B | 50% | 23.12 | 29.88 | 38.04 | 27.57 | **28.00** | 51.74 | 33.93 | 49.17 | 35.18 | 8/8 |

<!-- paper-table-image -->
![V15.0 INT2 — Reasoning Results](../../logs/summaries/reasoning_tables/figures/v15_0_int2_reasoning.png)

[PDF](../../logs/summaries/reasoning_tables/figures/v15_0_int2_reasoning.pdf) · [SVG](../../logs/summaries/reasoning_tables/figures/v15_0_int2_reasoning.svg)
<!-- /paper-table-image -->












Scores are percentages. Use `acc_norm` when available and `acc` otherwise, matching the CSV lm-eval metric policy. ARC-C, ARC-E, HellaSwag, OBQA and PIQA use `acc_norm`; BoolQ, SIQA and Winogrande use `acc`.

GISP baseline values come from the completed local Qwen/Qwen3-4B pruning reproduction `GISP_pruning_qwen3_4b_gpu1_20261221_024109`, using its saved per-task metrics.

GISP and project runs use Qwen/Qwen3-4B.

Targets describe different budgets: INT1/INT2 use whole-model registered storage saving; INT0 (Zero) uses the selected fraction of all model weights; GISP uses the decoder sparsity threshold of its original pruning trajectory. Equal target labels do not establish equal parameter removal or storage. GISP and INT0 zero-mask tensors remain stored in dense BF16.

Average is the unweighted mean of all eight task scores, recomputed before rounding. It is left blank unless all eight results exist. `—` means unavailable, never zero. A completed target-task evaluation is included even if that model is still undergoing transfer evaluation.

V15.0 uses a shared calibration model for each target, evaluated on eight tasks. These are the original shared-calibration results; no dataset-conditioned transfer rows are imported.

Sources:

- [outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/arcc/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/arcc/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/arce/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/arce/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/boolq/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/boolq/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/hellaswag/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/hellaswag/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/obqa/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/obqa/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/piqa/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/piqa/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/siqa/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/siqa/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/winogrande/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/winogrande/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/arcc/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/arcc/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/arce/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/arce/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/boolq/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/boolq/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/hellaswag/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/hellaswag/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/obqa/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/obqa/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/piqa/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/piqa/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/siqa/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/siqa/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/winogrande/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/winogrande/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/arcc/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/arcc/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/arce/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/arce/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/boolq/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/boolq/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/hellaswag/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/hellaswag/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/obqa/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/obqa/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/piqa/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/piqa/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/siqa/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/siqa/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/winogrande/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/winogrande/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/arcc/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/arcc/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/arce/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/arce/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/boolq/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/boolq/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/hellaswag/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/hellaswag/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/obqa/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/obqa/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/piqa/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/piqa/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/siqa/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/siqa/metrics.json)
- [outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/winogrande/metrics.json](../../outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/winogrande/metrics.json)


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

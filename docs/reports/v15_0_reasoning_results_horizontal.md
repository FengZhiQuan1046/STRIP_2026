# V15.0 reasoning results with GISP baselines

Snapshot: 2026-12-21T01:56:17+08:00 (Asia/Taipei).

| Method | Backbone | Target | ARC-C | ARC-E | BoolQ | HellaSwag | OBQA | PIQA | SIQA | Winogrande | Average | Available |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense baseline | Qwen3-4B-Base | 0% | 51.45 | 76.05 | 82.84 | 73.65 | 40.80 | 77.97 | 50.05 | 70.56 | 65.42 | 8/8 |
| GISP baseline | Qwen3-4B-Base | 20% | **40.87** | **63.97** | 66.33 | **65.43** | **35.20** | **75.63** | **47.39** | **64.56** | **57.42** | 8/8 |
| GISP baseline | Qwen3-4B-Base | 30% | **29.86** | **50.46** | **63.27** | **55.09** | **32.40** | **71.33** | **42.43** | **59.51** | **50.54** | 8/8 |
| GISP baseline | Qwen3-4B-Base | 40% | **24.83** | **40.53** | **52.08** | **44.47** | **28.60** | **65.13** | **39.46** | **56.04** | **43.89** | 8/8 |
| GISP baseline | Qwen3-4B-Base | 50% | 22.87 | **34.47** | **62.14** | **34.46** | 27.40 | **58.27** | **36.23** | **53.04** | **41.11** | 8/8 |
| V15.0 INT2 | Qwen3-4B | 20% | 38.99 | 60.65 | **75.54** | 58.32 | 33.80 | 70.62 | 43.14 | 56.99 | 54.75 | 8/8 |
| V15.0 INT2 | Qwen3-4B | 30% | 27.22 | 45.54 | 49.17 | 41.53 | 28.20 | 63.11 | 34.44 | 52.49 | 42.71 | 8/8 |
| V15.0 INT2 | Qwen3-4B | 40% | 23.38 | 33.96 | 37.92 | 29.17 | 25.60 | 53.92 | 33.67 | 48.62 | 35.78 | 8/8 |
| V15.0 INT2 | Qwen3-4B | 50% | **23.12** | 29.88 | 38.04 | 27.57 | **28.00** | 51.74 | 33.93 | 49.17 | 35.18 | 8/8 |

<!-- paper-table-image -->
![V15.0 INT2 — Reasoning Results](../../logs/summaries/reasoning_tables/figures/v15_0_int2_reasoning.png)

[PDF](../../logs/summaries/reasoning_tables/figures/v15_0_int2_reasoning.pdf) · [SVG](../../logs/summaries/reasoning_tables/figures/v15_0_int2_reasoning.svg)
<!-- /paper-table-image -->








Scores are percentages. Use `acc_norm` when available and `acc` otherwise, matching the CSV lm-eval metric policy. ARC-C, ARC-E, HellaSwag, OBQA and PIQA use `acc_norm`; BoolQ, SIQA and Winogrande use `acc`.

GISP and Dense baseline values come only from `reference/all_results.csv`, filtered to `eval_suite=lm_eval`, `model=Qwen3-4B-Base` and `method` in `{Dense, GISP}`. The incompatible `mc_letter` suite is excluded. The CSV contains no V15.0/V15.1 results; those values come from the saved project metrics listed below.

The CSV labels its backbone `Qwen3-4B-Base`; project runs use `Qwen/Qwen3-4B`. These are retained as different model labels. The table does not establish identical checkpoints or evaluation implementations.

Targets describe different budgets: INT1/INT2 use whole-model registered storage saving; INT0 (Zero) uses the selected fraction of all model weights; GISP uses its CSV pruning setting. Equal target labels do not establish equal parameter removal or storage. INT0 denotes the zeroing ablation; its tensors remain stored in dense BF16.

Average is the unweighted mean of all eight task scores, recomputed before rounding. It is left blank unless all eight results exist. `—` means unavailable, never zero. A completed target-task evaluation is included even if that model is still undergoing transfer evaluation.

V15.0 uses a shared calibration model for each target, evaluated on eight tasks. These are the original shared-calibration results; no dataset-conditioned transfer rows are imported.

Sources:

- [reference/all_results.csv](../../reference/all_results.csv)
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

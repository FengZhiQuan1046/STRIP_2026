# GISP vs. GISP_2bit — Reasoning Results

Snapshot: 2026-12-21T02:20:50+08:00 (Asia/Taipei).

| Method | Backbone | Target | ARC-C | ARC-E | BoolQ | HellaSwag | OBQA | PIQA | SIQA | Winogrande | Average | Available |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense baseline | Qwen3-4B-Base | 0% | 51.45 | 76.05 | 82.84 | 73.65 | 40.80 | 77.97 | 50.05 | 70.56 | 65.42 | 8/8 |
| GISP baseline | Qwen3-4B-Base | 20% | **40.87** | **63.97** | 66.33 | **65.43** | **35.20** | **75.63** | **47.39** | **64.56** | **57.42** | 8/8 |
| GISP baseline | Qwen3-4B-Base | 30% | 29.86 | 50.46 | 63.27 | **55.09** | **32.40** | **71.33** | **42.43** | **59.51** | **50.54** | 8/8 |
| GISP baseline | Qwen3-4B-Base | 40% | 24.83 | 40.53 | 52.08 | **44.47** | 28.60 | **65.13** | **39.46** | **56.04** | 43.89 | 8/8 |
| GISP baseline | Qwen3-4B-Base | 50% | 22.87 | 34.47 | **62.14** | **34.46** | 27.40 | 58.27 | **36.23** | **53.04** | **41.11** | 8/8 |
| GISP_2bit | Qwen3-4B | 20% | **40.87** | 60.61 | **74.68** | 45.53 | 31.40 | 68.28 | 42.12 | 56.12 | 52.45 | 8/8 |
| GISP_2bit | Qwen3-4B | 30% | **36.18** | **55.77** | **73.67** | 42.81 | 29.80 | 66.92 | 39.15 | 54.85 | 49.89 | 8/8 |
| GISP_2bit | Qwen3-4B | 40% | **32.00** | **47.56** | **65.54** | 38.63 | **29.60** | 62.24 | 36.75 | 50.36 | **45.33** | 8/8 |
| GISP_2bit | Qwen3-4B | 50% | **29.27** | **37.92** | 56.24 | 33.92 | **28.00** | **58.71** | 34.19 | 49.57 | 40.98 | 8/8 |

![GISP vs. GISP_2bit — Reasoning Results](../../logs/summaries/reasoning_tables/figures/gisp_vs_gisp_2bit_reasoning.png)

[PNG](../../logs/summaries/reasoning_tables/figures/gisp_vs_gisp_2bit_reasoning.png) · [PDF](../../logs/summaries/reasoning_tables/figures/gisp_vs_gisp_2bit_reasoning.pdf) · [SVG](../../logs/summaries/reasoning_tables/figures/gisp_vs_gisp_2bit_reasoning.svg)

Metric: acc_norm when available; otherwise acc. Average: unweighted mean of eight tasks. Bold: higher score at the same target; ties both bold.

Baselines: Qwen3-4B-Base, from reference/all_results.csv (lm_eval). GISP_2bit: Qwen3-4B. Different checkpoints are not assumed identical.

Target: GISP = CSV pruning setting; GISP_2bit = selected decoder parameter fraction, not whole-model storage saving.

GISP_2bit storage savings at targets 20/30/40/50%: 15.31/22.93/30.63/38.16%. No cross-dataset transfer scores are included.

GISP_2bit uses the completed run below; the later 0310 run was superseded before calibration.

[Original GISP_2bit report](GISP_2bit_qwen3_4b_gpu0_20261219_0259.md)

Sources:

- [reference/all_results.csv](../../reference/all_results.csv)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/arcc/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/arcc/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/arce/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/arce/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/boolq/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/boolq/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/hellaswag/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/hellaswag/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/obqa/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/obqa/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/piqa/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/piqa/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/siqa/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/siqa/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/winogrande/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.2/winogrande/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/arcc/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/arcc/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/arce/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/arce/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/boolq/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/boolq/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/hellaswag/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/hellaswag/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/obqa/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/obqa/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/piqa/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/piqa/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/siqa/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/siqa/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/winogrande/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.3/winogrande/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/arcc/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/arcc/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/arce/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/arce/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/boolq/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/boolq/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/hellaswag/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/hellaswag/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/obqa/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/obqa/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/piqa/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/piqa/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/siqa/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/siqa/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/winogrande/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.4/winogrande/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/arcc/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/arcc/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/arce/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/arce/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/boolq/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/boolq/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/hellaswag/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/hellaswag/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/obqa/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/obqa/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/piqa/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/piqa/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/siqa/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/siqa/metrics.json)
- [outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/winogrande/metrics.json](../../outputs/baselines/GISP_2bit/Qwen3-4B/GISP_2bit_qwen3_4b_gpu0_20261219_0259/selected_0.5/winogrande/metrics.json)

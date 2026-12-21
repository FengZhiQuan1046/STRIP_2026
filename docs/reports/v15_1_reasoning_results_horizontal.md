# V15.1 reasoning results with GISP baselines

Snapshot: 2026-12-21T01:56:17+08:00 (Asia/Taipei).

## INT1

| Method | Backbone | Target | ARC-C | ARC-E | BoolQ | HellaSwag | OBQA | PIQA | SIQA | Winogrande | Average | Available |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense baseline | Qwen3-4B-Base | 0% | 51.45 | 76.05 | 82.84 | 73.65 | 40.80 | 77.97 | 50.05 | 70.56 | 65.42 | 8/8 |
| GISP baseline | Qwen3-4B-Base | 20% | 40.87 | 63.97 | 66.33 | **65.43** | 35.20 | 75.63 | 47.39 | 64.56 | 57.42 | 8/8 |
| GISP baseline | Qwen3-4B-Base | 30% | 29.86 | 50.46 | 63.27 | **55.09** | 32.40 | 71.33 | 42.43 | 59.51 | 50.54 | 8/8 |
| GISP baseline | Qwen3-4B-Base | 40% | **24.83** | **40.53** | **52.08** | **44.47** | 28.60 | 65.13 | 39.46 | 56.04 | 43.89 | 8/8 |
| GISP baseline | Qwen3-4B-Base | 50% | 22.87 | **34.47** | **62.14** | 34.46 | 27.40 | 58.27 | 36.23 | 53.04 | 41.11 | 8/8 |
| V15.1 INT1 | Qwen3-4B | 20% | **46.84** | **75.04** | **79.85** | 61.96 | — | — | — | — | — | 4/8 |
| V15.1 INT1 | Qwen3-4B | 30% | **40.87** | **66.96** | **63.70** | 50.57 | — | — | — | — | — | 4/8 |
| V15.1 INT1 | Qwen3-4B | 40% | 20.48 | 32.03 | 38.35 | 27.90 | — | — | — | — | — | 4/8 |
| V15.1 INT1 | Qwen3-4B | 50% | **23.72** | 25.72 | 61.87 | — | — | — | — | — | — | 3/8 |

<!-- paper-table-image -->
![V15.1 INT1 — Reasoning Results](../../logs/summaries/reasoning_tables/figures/v15_1_int1_reasoning.png)

[PDF](../../logs/summaries/reasoning_tables/figures/v15_1_int1_reasoning.pdf) · [SVG](../../logs/summaries/reasoning_tables/figures/v15_1_int1_reasoning.svg)
<!-- /paper-table-image -->








## INT2

| Method | Backbone | Target | ARC-C | ARC-E | BoolQ | HellaSwag | OBQA | PIQA | SIQA | Winogrande | Average | Available |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense baseline | Qwen3-4B-Base | 0% | 51.45 | 76.05 | 82.84 | 73.65 | 40.80 | 77.97 | 50.05 | 70.56 | 65.42 | 8/8 |
| GISP baseline | Qwen3-4B-Base | 20% | 40.87 | 63.97 | 66.33 | **65.43** | 35.20 | **75.63** | **47.39** | **64.56** | 57.42 | 8/8 |
| GISP baseline | Qwen3-4B-Base | 30% | 29.86 | 50.46 | **63.27** | 55.09 | 32.40 | **71.33** | **42.43** | **59.51** | 50.54 | 8/8 |
| GISP baseline | Qwen3-4B-Base | 40% | 24.83 | 40.53 | 52.08 | 44.47 | 28.60 | 65.13 | **39.46** | **56.04** | 43.89 | 8/8 |
| GISP baseline | Qwen3-4B-Base | 50% | 22.87 | 34.47 | **62.14** | **34.46** | **27.40** | 58.27 | **36.23** | **53.04** | **41.11** | 8/8 |
| V15.1 INT2 | Qwen3-4B | 20% | **44.80** | **72.01** | **76.91** | 61.82 | **37.20** | 73.07 | 46.37 | 58.72 | **58.86** | 8/8 |
| V15.1 INT2 | Qwen3-4B | 30% | **37.20** | **58.00** | 62.54 | **56.24** | **34.20** | 70.08 | 40.58 | 56.43 | **51.91** | 8/8 |
| V15.1 INT2 | Qwen3-4B | 40% | **30.55** | **50.38** | **53.91** | **47.33** | **30.00** | **66.27** | 37.15 | 51.85 | **45.93** | 8/8 |
| V15.1 INT2 | Qwen3-4B | 50% | **25.34** | **36.99** | 54.71 | 33.12 | 25.60 | **59.41** | 33.01 | 52.72 | 40.11 | 8/8 |

<!-- paper-table-image -->
![V15.1 INT2 — Reasoning Results](../../logs/summaries/reasoning_tables/figures/v15_1_int2_reasoning.png)

[PDF](../../logs/summaries/reasoning_tables/figures/v15_1_int2_reasoning.pdf) · [SVG](../../logs/summaries/reasoning_tables/figures/v15_1_int2_reasoning.svg)
<!-- /paper-table-image -->








## INT0 (Zero)

| Method | Backbone | Target | ARC-C | ARC-E | BoolQ | HellaSwag | OBQA | PIQA | SIQA | Winogrande | Average | Available |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dense baseline | Qwen3-4B-Base | 0% | 51.45 | 76.05 | 82.84 | 73.65 | 40.80 | 77.97 | 50.05 | 70.56 | 65.42 | 8/8 |
| GISP baseline | Qwen3-4B-Base | 20% | 40.87 | 63.97 | 66.33 | **65.43** | 35.20 | **75.63** | **47.39** | **64.56** | 57.42 | 8/8 |
| GISP baseline | Qwen3-4B-Base | 30% | 29.86 | 50.46 | **63.27** | **55.09** | **32.40** | **71.33** | **42.43** | **59.51** | **50.54** | 8/8 |
| GISP baseline | Qwen3-4B-Base | 40% | 24.83 | 40.53 | **52.08** | **44.47** | **28.60** | **65.13** | 39.46 | **56.04** | **43.89** | 8/8 |
| GISP baseline | Qwen3-4B-Base | 50% | **22.87** | **34.47** | **62.14** | **34.46** | **27.40** | **58.27** | **36.23** | **53.04** | **41.11** | 8/8 |
| V15.1 INT0 (Zero) | Qwen3-4B | 20% | **45.56** | **71.51** | **72.26** | 61.31 | **38.60** | 73.07 | 45.85 | 62.27 | **58.81** | 8/8 |
| V15.1 INT0 (Zero) | Qwen3-4B | 30% | **38.40** | **61.45** | 51.44 | 50.80 | 32.20 | 70.08 | 41.91 | 55.17 | 50.18 | 8/8 |
| V15.1 INT0 (Zero) | Qwen3-4B | 40% | **27.65** | **46.21** | 39.27 | 37.86 | 27.00 | 63.55 | **39.71** | 52.96 | 41.78 | 8/8 |
| V15.1 INT0 (Zero) | Qwen3-4B | 50% | 22.61 | 32.79 | 40.52 | 28.97 | 25.60 | 57.34 | 35.11 | 51.78 | 36.84 | 8/8 |
| V15.1 INT0 (superseded INT2-mask control) | Qwen3-4B | 20% | 43.69 | — | — | — | — | — | — | — | — | 1/8 |
| V15.1 INT0 (superseded INT2-mask control) | Qwen3-4B | 30% | 34.98 | — | — | — | — | — | — | — | — | 1/8 |

<!-- paper-table-image -->
![V15.1 INT0 (Zero) — Reasoning Results](../../logs/summaries/reasoning_tables/figures/v15_1_int0_reasoning.png)

[PDF](../../logs/summaries/reasoning_tables/figures/v15_1_int0_reasoning.pdf) · [SVG](../../logs/summaries/reasoning_tables/figures/v15_1_int0_reasoning.svg)
<!-- /paper-table-image -->








Scores are percentages. Use `acc_norm` when available and `acc` otherwise, matching the CSV lm-eval metric policy. ARC-C, ARC-E, HellaSwag, OBQA and PIQA use `acc_norm`; BoolQ, SIQA and Winogrande use `acc`.

GISP and Dense baseline values come only from `reference/all_results.csv`, filtered to `eval_suite=lm_eval`, `model=Qwen3-4B-Base` and `method` in `{Dense, GISP}`. The incompatible `mc_letter` suite is excluded. The CSV contains no V15.0/V15.1 results; those values come from the saved project metrics listed below.

The CSV labels its backbone `Qwen3-4B-Base`; project runs use `Qwen/Qwen3-4B`. These are retained as different model labels. The table does not establish identical checkpoints or evaluation implementations.

Targets describe different budgets: INT1/INT2 use whole-model registered storage saving; INT0 (Zero) uses the selected fraction of all model weights; GISP uses its CSV pruning setting. Equal target labels do not establish equal parameter removal or storage. INT0 denotes the zeroing ablation; its tensors remain stored in dense BF16.

Average is the unweighted mean of all eight task scores, recomputed before rounding. It is left blank unless all eight results exist. `—` means unavailable, never zero. A completed target-task evaluation is included even if that model is still undergoing transfer evaluation.

Each V15.1 task cell uses only `model.datasets[model.task]`; all cross-dataset evaluations are excluded. The INT1 campaign is still running, so this is a snapshot. The superseded INT2-mask Zero control is retained as a separately labeled historical experiment: its target is the source INT2 storage setting, not its actual zeroed weight fraction. The parameter-fraction-matched Zero run is the replacement experiment. No V15.2–V15.5 rows are included.

Sources:

- [reference/all_results.csv](../../reference/all_results.csv)
- [logs/summaries/stripv15_1/Qwen3-4B/v15_1_qwen3_4b_gpu1_20261219_1358/status.json](../../logs/summaries/stripv15_1/Qwen3-4B/v15_1_qwen3_4b_gpu1_20261219_1358/status.json)
- [logs/summaries/stripv15_1_1bit/Qwen3-4B/v15_1_1bit_qwen3_4b_gpu1_20261220_152510/status.json](../../logs/summaries/stripv15_1_1bit/Qwen3-4B/v15_1_1bit_qwen3_4b_gpu1_20261220_152510/status.json)
- [logs/summaries/stripv15_1_zero/Qwen3-4B/v15_1_zero_fraction_qwen3_4b_gpu0_20261220_155047/status.json](../../logs/summaries/stripv15_1_zero/Qwen3-4B/v15_1_zero_fraction_qwen3_4b_gpu0_20261220_155047/status.json)
- [logs/summaries/stripv15_1_zero/Qwen3-4B/v15_1_zero_qwen3_4b_gpu0_20261220_153752/status.json](../../logs/summaries/stripv15_1_zero/Qwen3-4B/v15_1_zero_qwen3_4b_gpu0_20261220_153752/status.json)

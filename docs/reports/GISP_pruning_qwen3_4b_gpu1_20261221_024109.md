# GISP pruning reproduction: Qwen3-4B

Status: complete

GPU1. Original zero-masking pruning; all stored tensors retain native BF16/FP32 precision.

Latest progress: {"event": "complete", "time": "2026-12-22 12:37:09"}

| Decoder sparsity threshold | Measured decoder sparsity | Selected whole-model weight fraction | Task | Accuracy | Accuracy normalized |
| --- | --- | --- | --- | --- | --- |
| 0.2 | 0.201568 | 0.182029 | boolq | 0.8247706422018348 |  |
| 0.2 | 0.201568 | 0.182029 | arce | 0.6927609427609428 | 0.6721380471380471 |
| 0.2 | 0.201568 | 0.182029 | arcc | 0.39590443686006827 | 0.4249146757679181 |
| 0.2 | 0.201568 | 0.182029 | hellaswag | 0.40579565823541125 | 0.5388368850826528 |
| 0.2 | 0.201568 | 0.182029 | obqa | 0.23 | 0.33 |
| 0.2 | 0.201568 | 0.182029 | winogrande | 0.6266771902131019 |  |
| 0.2 | 0.201568 | 0.182029 | piqa | 0.6877040261153428 | 0.6811751904243744 |
| 0.2 | 0.201568 | 0.182029 | siqa | 0.4437052200614125 |  |
| 0.3 | 0.305433 | 0.275850 | boolq | 0.7477064220183486 |  |
| 0.3 | 0.305433 | 0.275850 | arce | 0.5664983164983165 | 0.5252525252525253 |
| 0.3 | 0.305433 | 0.275850 | arcc | 0.310580204778157 | 0.3302047781569966 |
| 0.3 | 0.305433 | 0.275850 | hellaswag | 0.3309101772555268 | 0.4326827325234017 |
| 0.3 | 0.305433 | 0.275850 | obqa | 0.188 | 0.3 |
| 0.3 | 0.305433 | 0.275850 | winogrande | 0.5982636148382005 |  |
| 0.3 | 0.305433 | 0.275850 | piqa | 0.6305767138193689 | 0.6316648531011969 |
| 0.3 | 0.305433 | 0.275850 | siqa | 0.39355168884339814 |  |
| 0.4 | 0.403533 | 0.364465 | boolq | 0.6495412844036698 |  |
| 0.4 | 0.403533 | 0.364465 | arce | 0.4511784511784512 | 0.42213804713804715 |
| 0.4 | 0.403533 | 0.364465 | arcc | 0.24146757679180889 | 0.26109215017064846 |
| 0.4 | 0.403533 | 0.364465 | hellaswag | 0.2847042421828321 | 0.3430591515634336 |
| 0.4 | 0.403533 | 0.364465 | obqa | 0.162 | 0.266 |
| 0.4 | 0.403533 | 0.364465 | winogrande | 0.5217048145224941 |  |
| 0.4 | 0.403533 | 0.364465 | piqa | 0.5995647442872688 | 0.5984766050054406 |
| 0.4 | 0.403533 | 0.364465 | siqa | 0.372057318321392 |  |
| 0.5 | 0.500797 | 0.452323 | boolq | 0.5418960244648318 |  |
| 0.5 | 0.500797 | 0.452323 | arce | 0.35942760942760943 | 0.3413299663299663 |
| 0.5 | 0.500797 | 0.452323 | arcc | 0.2175767918088737 | 0.24232081911262798 |
| 0.5 | 0.500797 | 0.452323 | hellaswag | 0.2695678151762597 | 0.2913762198765186 |
| 0.5 | 0.500797 | 0.452323 | obqa | 0.162 | 0.28 |
| 0.5 | 0.500797 | 0.452323 | winogrande | 0.5146014206787688 |  |
| 0.5 | 0.500797 | 0.452323 | piqa | 0.5696409140369967 | 0.5489662676822633 |
| 0.5 | 0.500797 | 0.452323 | siqa | 0.3510747185261003 |  |

## Protocol

Original GISP first-order global Attention+MLP pruning, native seven-task CMQA calibration, 512000-token budget, 112-step linear schedule toward 0.7, seed 0, skip first 10% and last decoder layer, no rollback or fine-tuning

Evaluation thresholds 0.2/0.3/0.4/0.5 follow upstream `check_sparsity(real_pruning=False)`: one minus nonzero decoder linear weights divided by all decoder parameters. Embeddings and LM head are excluded from that denominator. Dense BF16 storage is unchanged by zero masking; this is not a byte-saving measurement.

Each threshold evaluates all eight tasks on one shared CMQA-calibrated model. There are no dataset-specific calibration/transfer sweeps. Complete per-task evaluations are written immediately; pending cells are not results.

## Compatibility and execution details

- Execute upstream obtain_info_iterative and prune_oneshot directly from the local GISP source.
- Use native Qwen3 SDPA forward, head_dim and q/k norms; upstream Qwen2 forward is incompatible.
- Original GQA masking zeros Q rows and O columns; shared K/V parameters remain unchanged. Native Qwen3 gives equivalent active-head outputs without replacing attention forward.
- Reuse the audited Qwen3 calibration adapter: one-sequence gradient microbatches with exact native batch token weights. BF16 accumulation order can differ from upstream dynamic batches.
- Retain audited BoolQ cache alias and Winogrande string-label normalization.
- Evaluate the upstream dense zero-mask representation. No low-bit conversion, no scale fitting, and no physical matrix shrinking.
- Evaluate the original seven CMQA tasks plus SIQA; SIQA is evaluation-only.
- Stop this trajectory after all four measured decoder-sparsity thresholds are evaluated; later schedule steps are not needed for the requested baseline.

Masks, per-step scores, calibration data, model configuration and source snapshots are retained. The original pretrained checkpoint plus a saved mask exactly reconstructs the pruned model; weights are never trained. Use `--resume` with unchanged sources/settings to recover the latest committed step.

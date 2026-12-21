# GISP pruning reproduction: Qwen3-4B

Status: calibrating

GPU1. Original zero-masking pruning; all stored tensors retain native BF16/FP32 precision.

Latest progress: {"event": "gradient_progress", "positive": false, "options_done": 2560, "time": "2026-12-21 14:47:08"}

| Decoder sparsity threshold | Measured decoder sparsity | Selected whole-model weight fraction | Task | Accuracy | Accuracy normalized |
| --- | --- | --- | --- | --- | --- |
| Pending | | | | | |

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

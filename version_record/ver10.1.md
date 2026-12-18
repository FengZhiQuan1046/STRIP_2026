# v10.1: Folded-LoRA full-width INT8+ with reasoning and generation controls

## Identity and status

Current documented V10 family; two production run families and overhead controls retained.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Fit ordinary BF16 LoRA, fold each adapter into its original projection, and calibrate full-width Gate/Up/Down. Quantize attention Q/K/V/O and token embeddings as well. Use per-output-row symmetric signed INT8 codes packed two per INT16 word, with FP32 scales and BF16 operands/FP32 accumulation. Norms and untied output/task heads retain their declared original precision. Attention pruning, FFN pruning and post-quantization recovery are disabled. Preserve generation rank-16 and Qwen3-8B reasoning rank-32 experiment identities. Compare same-run bf16_baseline with int8plus_final; overhead controls additionally include plain BF16, BF16 LoRA and MLP-only folded INT8. These are scope controls, not separately proven chronological algorithms. Full dimensions preserve logical dense FLOPs; packing and dequantization overhead can prevent latency improvement.

## Evidence

- [stripv10_runtime.py](../methods/stripv10/stripv10_runtime.py)
- [stripv10_packed.py](../methods/stripv10/stripv10_packed.py)
- [stripv10_triton.py](../methods/stripv10/stripv10_triton.py)
- [version_record/ver10.md](ver10.md)
- [logs/stripv10](../logs/stripv10)
- [cmd/stripv10_reasoning](../cmd/stripv10_reasoning)
- [cmd/stripv10_generation](../cmd/stripv10_generation)

## Retained run examples

- [stripv10_generation_bf16_r16_int8plus_no_pruning_20261202_185058_2990519](../logs/stripv10/Meta-Llama-3-8B/gsm8k/stripv10/stripv10_generation_bf16_r16_int8plus_no_pruning_20261202_185058_2990519/logging_stripv10.log)
- [stripv10_qwen3_8b_reasoning_bf16_r32_int8plus_no_pruning_20261202_204333_3221083](../logs/stripv10/Qwen3-8B/arcc/stripv10/stripv10_qwen3_8b_reasoning_bf16_r32_int8plus_no_pruning_20261202_204333_3221083/logging_stripv10.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Weight storage precision and arithmetic precision are reported separately. A fit-only result, a synthetic overhead benchmark and a compressed-model task result must remain separately identified.

[Base V10 specification](ver10.md) · [Revision index](revision_index.md)

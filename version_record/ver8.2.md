# v8.2: Packed FP8 Up/Down and two-lane BF16 execution

## Identity and status

Implemented reasoning compression family; FP8/BF16 run retained.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Keep attention and Gate in BF16; quantize full-width FFN Up and Down to scaled FP8 E4M3FN, packing two byte codes into each INT16 word. Decode weights for BF16 operands with FP32 accumulation, preserve each lane contribution and merge Down outputs. Calibrate clipping using complete FFN output error, not independently quantized weight MSE alone. Evaluate before/after optional continuation LoRA recovery or an extra low-rank recovery adapter. Storage format is FP8; compute is not a native FP8 GEMM claim. No intermediate channels are structurally pruned.

## Evidence

- [stripv8_packed.py](../methods/stripv8/stripv8_packed.py)
- [stripv8_triton.py](../methods/stripv8/stripv8_triton.py)
- [stripv8_runtime.py](../methods/stripv8/stripv8_runtime.py)
- [version_record/ver8.md](ver8.md)
- [logs/stripv8](../logs/stripv8)

## Retained run examples

- [stripv8_reasoning_fp8_bf16_20261201_041325_108354](../logs/stripv8/arcc/stripv8_reasoning_fp8_bf16_20261201_041325_108354/logging_stripv8.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Weight storage precision and arithmetic precision are reported separately. A fit-only result, a synthetic overhead benchmark and a compressed-model task result must remain separately identified.

[Base V8 specification](ver8.md) · [Revision index](revision_index.md) · [Previous](ver8.1.md) · [Next](ver8.3.md)

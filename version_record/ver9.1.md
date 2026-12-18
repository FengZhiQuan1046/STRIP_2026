# v9.1: Shared-exponent Gate/Up/Down quantization runtime

## Identity and status

Implemented callable compression path; no separate completed production quantization run established.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Quantize all three FFN backbone projections, including Gate, while retaining full attention and intermediate widths. Pack two signed 5-bit magnitudes and one shared 4-bit exponent into a 16-bit word, with separate signs and scales. Use custom reference/Triton decoding followed by BF16 dot products and FP32 accumulation. Jointly calibrate Gate/Up/Down against the original full FFN output; optional recovery updates Up/Down LoRA or added adapters. This format differs from V8 FP8 E4M3FN and must not be renamed INT8 or treated as two independent exponent codes.

## Evidence

- [stripv9_packed.py](../methods/stripv9/stripv9_packed.py)
- [stripv9_triton.py](../methods/stripv9/stripv9_triton.py)
- [stripv9_runtime.py](../methods/stripv9/stripv9_runtime.py)
- [version_record/ver9.md](ver9.md)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Weight storage precision and arithmetic precision are reported separately. A fit-only result, a synthetic overhead benchmark and a compressed-model task result must remain separately identified.

[Base V9 specification](ver9.md) · [Revision index](revision_index.md) · [Next](ver9.2.md)

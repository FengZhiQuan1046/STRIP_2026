# v8.6: Explicit overhead scopes and isolated legacy controls

## Identity and status

Current documented overhead interpretation; output/accounting revision.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Keep full-attention FP8 Up/Down overhead rows as the main V8 path; their original measurement identifiers may still say mlp_fp8. Preserve raw values when relabeling. Gate/Up/Down FP8 is a different quantization-scope control. Move legacy attention-factorization measurements out of the main comparison and retain their separate location. Distinguish persistent packed-weight bytes, temporary dequantized tiles, measured peak memory and latency. Synthetic overhead results are not trained-model task accuracy.

## Evidence

- [logs/stripv8/overhead](../logs/stripv8/overhead)
- [logs/stripv8/overhead/legacy_attention_factorization](../logs/stripv8/overhead/legacy_attention_factorization)
- [version_record/ver8.md](ver8.md)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Weight storage precision and arithmetic precision are reported separately. A fit-only result, a synthetic overhead benchmark and a compressed-model task result must remain separately identified.

[Base V8 specification](ver8.md) · [Revision index](revision_index.md) · [Previous](ver8.5.md)

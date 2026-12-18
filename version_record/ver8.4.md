# v8.4: Generation BF16 fit only without pruning or FP8 replacement

## Identity and status

Implemented generation entry behavior; no_pruning run retained.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Use rank-16 BF16 LoRA and all available deduplicated, evaluation-disjoint generation training rows. Do not reserve guide/search rows for pruning. Evaluate during fitting and after the final optimizer update, then stop. Do not run attention pruning, FP8 Up/Down replacement, recovery or compression benchmarks. Its BF16 output is not evidence for the quantized reasoning implementation. The distinction is explicit in the current V8 specification.

## Evidence

- [stripv8_generation.py](../methods/stripv8/stripv8_generation.py)
- [version_record/ver8.md](ver8.md)
- [logs/stripv8](../logs/stripv8)

## Retained run examples

- [stripv8_generation_bf16_r16_no_pruning_20261202_041622_1537815](../logs/stripv8/generation/gsm8k/stripv8_generation_bf16_r16_no_pruning_20261202_041622_1537815/logging_stripv8.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Weight storage precision and arithmetic precision are reported separately. A fit-only result, a synthetic overhead benchmark and a compressed-model task result must remain separately identified.

[Base V8 specification](ver8.md) · [Revision index](revision_index.md) · [Previous](ver8.3.md) · [Next](ver8.5.md)

# v8.3: Generation extension and rank-16 fitting

## Identity and status

Historical generation_fp8_bf16 and generation_fp8_bf16_r16 launches.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Extend the V8 workflow to generation and include rank-16 adaptation settings. These historical launch names are preserved, but names alone do not prove FP8 replacement completed. Identify actual bf16_baseline, quantized-before-recovery and quantized-after-recovery phases in logs before classifying a score. The current generation entry no longer invokes that compression sequence; it is the fit-only branch below. Do not conflate historical launch intent with current entry behavior.

## Evidence

- [stripv8_generation.py](../methods/stripv8/stripv8_generation.py)
- [cmd/stripv8_generation](../cmd/stripv8_generation)
- [logs/stripv8](../logs/stripv8)

## Retained run examples

- [stripv8_generation_fp8_bf16_20261201_224352_1007793](../logs/stripv8/generation/natural_question/stripv8_generation_fp8_bf16_20261201_224352_1007793/logging_stripv8.log)
- [stripv8_generation_fp8_bf16_r16_20261202_000714_1139221](../logs/stripv8/generation/natural_question/stripv8_generation_fp8_bf16_r16_20261202_000714_1139221/logging_stripv8.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Weight storage precision and arithmetic precision are reported separately. A fit-only result, a synthetic overhead benchmark and a compressed-model task result must remain separately identified.

[Base V8 specification](ver8.md) · [Revision index](revision_index.md) · [Previous](ver8.2.md) · [Next](ver8.4.md)

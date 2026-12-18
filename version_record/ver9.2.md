# v9.2: BF16 fit-only standard entries

## Identity and status

Current standard reasoning/generation behavior; reasoning_bf16_fit_only launch retained.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Standard reasoning and generation entries train/evaluate ordinary BF16 LoRA on all available training rows, without holding out pruning guide/search sets, and stop after the final training evaluation. They do not invoke shared-exponent conversion, calibration, recovery or compression benchmarking. Those implementations remain callable directly, so runtime availability and actual entry execution are different claims. Scores-only output compaction is a logging option, not quantization. Historical fit-only scores cannot be used as measurements of the shared-exponent representation.

## Evidence

- [stripv9_generation.py](../methods/stripv9/stripv9_generation.py)
- [run_reasoning.py](../run_reasoning.py)
- [version_record/ver9.md](ver9.md)
- [logs/stripv9](../logs/stripv9)

## Retained run examples

- [stripv9_reasoning_bf16_fit_only_20261202_173449_2830017](../logs/stripv9/arcc/stripv9_reasoning_bf16_fit_only_20261202_173449_2830017/logging_stripv9.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Weight storage precision and arithmetic precision are reported separately. A fit-only result, a synthetic overhead benchmark and a compressed-model task result must remain separately identified.

[Base V9 specification](ver9.md) · [Revision index](revision_index.md) · [Previous](ver9.1.md)

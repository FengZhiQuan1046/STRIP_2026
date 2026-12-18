# v8.1: Early memory-planning experiments and legacy attention scope

## Identity and status

Historical overhead/planning family; superseded scope.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Early reasoning_memory/planned_memory launches precede the documented FP8/BF16 experiment family. Legacy attention-factorization 50%/95% controls are preserved separately from the accepted V8 scope. Do not describe them as the current full-attention FP8-FFN method. A planning launch and a timing control do not establish full task accuracy or a production compressed checkpoint. The original preserved logs must resolve exact candidate dimensions.

## Evidence

- [logs/stripv8](../logs/stripv8)
- [logs/stripv8/overhead/legacy_attention_factorization](../logs/stripv8/overhead/legacy_attention_factorization)
- [version_record/ver8.md](ver8.md)

## Retained run examples

- [stripv8_reasoning_memory_20261130_180214_28003](../logs/stripv8/arcc/stripv8_reasoning_memory_20261130_180214_28003/logging_stripv8.log)
- [stripv8_reasoning_planned_memory_20261130_181116_29337](../logs/stripv8/arcc/stripv8_reasoning_planned_memory_20261130_181116_29337/logging_stripv8.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Weight storage precision and arithmetic precision are reported separately. A fit-only result, a synthetic overhead benchmark and a compressed-model task result must remain separately identified.

[Base V8 specification](ver8.md) · [Revision index](revision_index.md) · [Next](ver8.2.md)

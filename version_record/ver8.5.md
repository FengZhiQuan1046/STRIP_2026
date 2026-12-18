# v8.5: MBPP prompt correction in fit-only generation

## Identity and status

Historical mbpp_promptfix_r16_no_pruning experiment; input revision.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Correct the MBPP generation prompt while retaining rank-16 BF16 fitting and no compression. The promptfix run must be compared against matching prompt/data treatment; a score difference is not automatically an FP8 effect. The current V8 document records this input correction separately from quantization and recovery. No additional pruning algorithm is inferred from the run suffix.

## Evidence

- [version_record/ver8.md](ver8.md)
- [logs/stripv8](../logs/stripv8)
- [cmd/stripv8_generation](../cmd/stripv8_generation)

## Retained run examples

- [stripv8_generation_mbpp_promptfix_r16_no_pruning_20261202_154100_2617341](../logs/stripv8/generation/mbpp/stripv8_generation_mbpp_promptfix_r16_no_pruning_20261202_154100_2617341/logging_stripv8.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Weight storage precision and arithmetic precision are reported separately. A fit-only result, a synthetic overhead benchmark and a compressed-model task result must remain separately identified.

[Base V8 specification](ver8.md) · [Revision index](revision_index.md) · [Previous](ver8.4.md) · [Next](ver8.6.md)

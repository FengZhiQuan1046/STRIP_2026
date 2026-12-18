# v6.6: Stable soft-prompt training controls

## Identity and status

Historical stable_v2 soft-prompt run family.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

The retained stable_v2 runs are distinguished from the first prompt run and subsequent three-model queue. Current soft-prompt runtime exposes a separate positive head learning rate, maximum gradient norm and optional non-reentrant gradient checkpointing, with argument validation. The stable_v2 name alone does not prove which of these controls first appeared in that exact historical process; use its logged hyperparameters for attribution. Preserve learned soft prompts and frozen-backbone adaptation semantics. Repeated interrupted/restarted tasks do not each receive a fabricated new algorithm ID.

## Evidence

- [stripv6_prompt_runtime.py](../methods/stripv6/stripv6_prompt_runtime.py)
- [logs/stripv6_prompt](../logs/stripv6_prompt)
- [cmd/stripv6_prompt_reasoning](../cmd/stripv6_prompt_reasoning)

## Retained run examples

- [stripv6_prompt_stable_v2_qwen3_4b_20261212_224617_three_models_20261212_224617_1442229](../logs/stripv6_prompt/Qwen3-4B/arce/stripv6_prompt/stripv6_prompt_stable_v2_qwen3_4b_20261212_224617_three_models_20261212_224617_1442229/logging_stripv6_prompt.log)
- [stripv6_prompt_stable_v2_qwen3_8b_20261212_224617_three_models_20261212_232227_1442944](../logs/stripv6_prompt/Qwen3-8B/arce/stripv6_prompt/stripv6_prompt_stable_v2_qwen3_8b_20261212_224617_three_models_20261212_232227_1442944/logging_stripv6_prompt.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V6 specification](ver6.md) · [Revision index](revision_index.md) · [Previous](ver6.5.md) · [Next](ver6.7.md)

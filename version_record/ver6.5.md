# v6.5: Learned soft-prompt adaptation instead of LoRA

## Identity and status

Implemented stripv6_prompt branch with reasoning/generation launches.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Freeze the pretrained backbone and train virtual input embedding tokens plus the reasoning head where required, instead of ordinary LoRA. Reuse V6 structural pruning afterward through projection wrappers. The prompt length default is 32 virtual tokens. Since no LoRA update exists, a LoRA-aligned pruning basis is invalid; use native or random bases. This branch performs optimization and is not the later pure-prompt frozen LM evaluation. Different model sizes and task reruns share this branch.

## Evidence

- [stripv6_prompt_runtime.py](../methods/stripv6/stripv6_prompt_runtime.py)
- [cmd/stripv6_prompt_reasoning](../cmd/stripv6_prompt_reasoning)
- [cmd/stripv6_prompt_generation](../cmd/stripv6_prompt_generation)
- [logs/stripv6_prompt](../logs/stripv6_prompt)

## Retained run examples

- [stripv6_prompt_qwen3_14b_20261212_234856_three_models_20261213_020008_1449336](../logs/stripv6_prompt/Qwen3-14B/arce/stripv6_prompt/stripv6_prompt_qwen3_14b_20261212_234856_three_models_20261213_020008_1449336/logging_stripv6_prompt.log)
- [stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261212_234903_1443450](../logs/stripv6_prompt/Qwen3-4B/arce/stripv6_prompt/stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261212_234903_1443450/logging_stripv6_prompt.log)
- [stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_054727_1457099](../logs/stripv6_prompt/Qwen3-4B/arcc/stripv6_prompt/stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_054727_1457099/logging_stripv6_prompt.log)
- [stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_063222_1461926](../logs/stripv6_prompt/Qwen3-4B/boolq/stripv6_prompt/stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_063222_1461926/logging_stripv6_prompt.log)
- [stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_125832_1473702](../logs/stripv6_prompt/Qwen3-4B/hellaswag/stripv6_prompt/stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_125832_1473702/logging_stripv6_prompt.log)
- [stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_172509_1481471](../logs/stripv6_prompt/Qwen3-4B/obqa/stripv6_prompt/stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_172509_1481471/logging_stripv6_prompt.log)
- [stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_181606_1486540](../logs/stripv6_prompt/Qwen3-4B/piqa/stripv6_prompt/stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_181606_1486540/logging_stripv6_prompt.log)
- [stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_201649_1487422](../logs/stripv6_prompt/Qwen3-4B/siqa/stripv6_prompt/stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_201649_1487422/logging_stripv6_prompt.log)
- [stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_213952_1492910](../logs/stripv6_prompt/Qwen3-4B/winogrande/stripv6_prompt/stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_213952_1492910/logging_stripv6_prompt.log)
- [stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_223920_1493399](../logs/stripv6_prompt/Qwen3-4B/natural_question/stripv6_prompt/stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261213_223920_1493399/logging_stripv6_prompt.log)
- [stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261214_014247_1500691](../logs/stripv6_prompt/Qwen3-4B/gsm8k/stripv6_prompt/stripv6_prompt_qwen3_4b_20261212_234856_three_models_20261214_014247_1500691/logging_stripv6_prompt.log)
- [stripv6_prompt_qwen3_4b_reasoning_20261212_213400_1441042](../logs/stripv6_prompt/Qwen3-4B/arcc/stripv6_prompt/stripv6_prompt_qwen3_4b_reasoning_20261212_213400_1441042/logging_stripv6_prompt.log)
- [stripv6_prompt_qwen3_8b_20261212_234856_three_models_20261213_002718_1448737](../logs/stripv6_prompt/Qwen3-8B/arce/stripv6_prompt/stripv6_prompt_qwen3_8b_20261212_234856_three_models_20261213_002718_1448737/logging_stripv6_prompt.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V6 specification](ver6.md) · [Revision index](revision_index.md) · [Previous](ver6.4.md) · [Next](ver6.6.md)

# v6.3: Qwen3-4B matched prompt/response reasoning data

## Identity and status

Historical matched_v2 experiment; input-protocol revision.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Use prepared local prompt/response train/evaluation files for Qwen3-4B. The retained hyperparameters explicitly record reasoning_input_format=prompt_response. Keep the V6 pruning search and isolation between guide/search/verification and official examples. Input matching is specific to the historical repository pipeline; it must not be called the later V14 native GISP continuation protocol. BoolQ passage omissions were found in the broader experiment history, so historical scores require their actual saved prompts rather than assumptions from current preprocessing.

## Evidence

- [cmd/stripv6_reasoning/prepare_matched_data.py](../cmd/stripv6_reasoning/prepare_matched_data.py)
- [cmd/stripv6_reasoning/qwen3_4b.sh](../cmd/stripv6_reasoning/qwen3_4b.sh)
- [logs/stripv6](../logs/stripv6)

## Retained run examples

- [stripv6_qwen3_4b_matched_v2_20261210_041258_1293479](../logs/stripv6/Qwen3-4B/arcc/stripv6/stripv6_qwen3_4b_matched_v2_20261210_041258_1293479/logging_stripv6.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V6 specification](ver6.md) · [Revision index](revision_index.md) · [Previous](ver6.2.md) · [Next](ver6.4.md)

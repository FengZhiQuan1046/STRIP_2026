# v6.4: Qwen3 generation experiment

## Identity and status

Historical nlg_v1 launch; same pruning family.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Apply the V6 family to generation tasks using a BF16 LoRA fitting stage followed by calibration/pruning and decoded task evaluation. The surviving launch uses a 2,000-update training budget, unlike the no-training pure-prompt branch below. Keep generation metrics and task-specific decoding distinct from reasoning answer classification. Natural Questions Open, GSM8K and MBPP are separate datasets within this experiment protocol.

## Evidence

- [cmd/stripv6_generation](../cmd/stripv6_generation)
- [logs/stripv6](../logs/stripv6)
- [stripv4_generation.py](../methods/stripv4/stripv4_generation.py)

## Retained run examples

- [stripv6_qwen3_4b_nlg_v1_20261210_235522_1333118](../logs/stripv6/Qwen3-4B/gsm8k/stripv6/stripv6_qwen3_4b_nlg_v1_20261210_235522_1333118/logging_stripv6.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V6 specification](ver6.md) · [Revision index](revision_index.md) · [Previous](ver6.3.md) · [Next](ver6.5.md)

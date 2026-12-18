# v6.7: Layer-order pruning with frozen pretrained answer scoring

## Identity and status

Latest implemented V6 branch; stripv6_layer pure_prompt run retained.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Replace adaptive 16-matrix scheduling with numeric transformer-layer order and one projection per pruning round. Order the six projection types consistently within each layer. In pure-prompt mode use the frozen pretrained transformer and its unchanged LM-head answer-token rows: no LoRA, no learned prompt tokens, no random classification head and zero optimization steps. Score candidate answer symbols including supported whitespace-token variants. Use the complete labeled evaluation split; reject a LoRA basis. This branch still uses historical answer-symbol scoring, not the later GISP full-continuation evaluator. The original ver6.md describes the base LoRA branch, not this extension.

## Evidence

- [stripv6_layer_runtime.py](../methods/stripv6/stripv6_layer_runtime.py)
- [stripv6_layer_prompt.py](../methods/stripv6/stripv6_layer_prompt.py)
- [cmd/stripv6_layer_reasoning/pure_prompt_gpu1.sh](../cmd/stripv6_layer_reasoning/pure_prompt_gpu1.sh)
- [logs/stripv6_layer/arcc/stripv6_layer_pure_prompt_qwen3_4b_20261213_032133_1456122](../logs/stripv6_layer/Qwen3-4B/arcc/stripv6_layer/stripv6_layer_pure_prompt_qwen3_4b_20261213_032133_1456122)

## Retained run examples

- [stripv6_layer_pure_prompt_qwen3_4b_20261213_032133_1456122](../npz_artifacts/logs/stripv6_layer/arcc/stripv6_layer_pure_prompt_qwen3_4b_20261213_032133_1456122/logging_stripv6_layer.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V6 specification](ver6.md) · [Revision index](revision_index.md) · [Previous](ver6.6.md)

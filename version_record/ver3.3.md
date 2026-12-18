# v3.3: Task-gradient gain selection and proxy screening

## Identity and status

Preserved taskgrad_fp32_proxy run family; optional branch, not the current CLI default.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Retain native spectral projections and compressed KV representation, but select gain directions using task-gradient information. Compute gain derivatives from native detector activations and output gradients without materializing dense dW. Proxy screening uses diagonal empirical-Fisher deletion damage to propose a bounded diverse candidate set before actual model evaluation/recovery. The proxy is not an exact loss change or a proof that a deletion is safe. Preserved run names are stripv3_taskgrad_fp32_proxy_predictions_20261030_032538 followed by task/run timestamps. Current CLI still offers activation versus task_gradient and exhaustive versus proxy; the latest attempted branch does not silently replace all defaults.

## Evidence

- [stripv3_runtime.py](../methods/stripv3/stripv3_runtime.py)
- [logs/stripv3](../logs/stripv3)
- [version_record/ver3.md](ver3.md)

## Retained run examples

- [stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261030_032540](../logs/stripv3/Meta-Llama-3-8B/arcc/stripv3/stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261030_032540/logging_stripv3.log)
- [stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261030_050730](../logs/stripv3/Meta-Llama-3-8B/arce/stripv3/stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261030_050730/logging_stripv3.log)
- [stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261030_071118](../logs/stripv3/Meta-Llama-3-8B/boolq/stripv3/stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261030_071118/logging_stripv3.log)
- [stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261030_124510](../logs/stripv3/Meta-Llama-3-8B/obqa/stripv3/stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261030_124510/logging_stripv3.log)
- [stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261030_151823](../logs/stripv3/Meta-Llama-3-8B/piqa/stripv3/stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261030_151823/logging_stripv3.log)
- [stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261030_192304](../logs/stripv3/Meta-Llama-3-8B/siqa/stripv3/stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261030_192304/logging_stripv3.log)
- [stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261030_235303](../logs/stripv3/Meta-Llama-3-8B/winogrande/stripv3/stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261030_235303/logging_stripv3.log)
- [stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261031_050010](../logs/stripv3/Meta-Llama-3-8B/hellaswag/stripv3/stripv3_taskgrad_fp32_proxy_predictions_20261030_032538_20261031_050010/logging_stripv3.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V3 specification](ver3.md) · [Revision index](revision_index.md) · [Previous](ver3.2.md)

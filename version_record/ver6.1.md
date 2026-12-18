# v6.1: Iterative 16-matrix pruning with frozen LoRA

## Identity and status

Original V6 family; backbone launch retained.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Fit LoRA on the intact model, freeze it, and process 16 previously untouched backbone matrices per round. Rank untouched matrices from current-model detector/output contribution, search basis and retention ratios, and commit a joint candidate while retaining all previous decisions. Native basis is the recorded launch default; random/LoRA basis variants must be identified explicitly. For a 32-layer six-projection model there are 192 target matrices and 12 batches. Use separate guide/search/verification data and record physical factor bytes separately from retained DEU counts.

## Evidence

- [stripv6_runtime.py](../methods/stripv6/stripv6_runtime.py)
- [version_record/ver6.md](ver6.md)
- [logs/stripv6](../logs/stripv6)
- [cmd/stripv6_reasoning](../cmd/stripv6_reasoning)

## Retained run examples

- [stripv6_backbone_20261124_015450_963742](../logs/stripv6/Meta-Llama-3-8B/arcc/stripv6/stripv6_backbone_20261124_015450_963742/logging_stripv6.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V6 specification](ver6.md) · [Revision index](revision_index.md) · [Next](ver6.2.md)

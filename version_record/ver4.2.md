# v4.2: Explicit search split and quality-constrained selection

## Identity and status

Historical second lora_rotation launch; search parameters retained.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Add explicit search-size and maximum-accuracy-drop settings to basis/retention selection. Historical hyperparameters include guide size 16, search size 64 and maximum accuracy drop 0.02. These are the historical small-search defaults, not the later V5/V6 512-example search. Search compares joint matrix interventions and retains an intact LoRA fallback when none passes. Official evaluation must remain distinguishable from internal selection.

## Evidence

- [logs/summaries/stripv4_reasoning_20261122_190052_1841491.json](../logs/summaries/stripv4_reasoning_20261122_190052_1841491.json)
- [version_record/ver4.md](ver4.md)

## Retained run examples

- [stripv4_lora_rotation_20261122_190050_1841491](../logs/stripv4/Meta-Llama-3-8B/arcc/stripv4/stripv4_lora_rotation_20261122_190050_1841491/logging_stripv4.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V4 specification](ver4.md) · [Revision index](revision_index.md) · [Previous](ver4.1.md) · [Next](ver4.3.md)

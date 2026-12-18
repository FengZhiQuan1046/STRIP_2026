# v4.1: LoRA-guided basis rotation

## Identity and status

Historical lora_rotation launch family.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Fit ordinary LoRA on the intact backbone, freeze it during search, and extract its effective update. Compare native, seeded random and LoRA-aligned backbone bases. A valid paired factor rotation preserves the original backbone matrix before pruning; keeping only selected components changes it. Adapter and task head remain fixed, so candidate differences come from backbone representation. The original rotation logs do not by themselves establish full-task completion or a globally optimal basis.

## Evidence

- [version_record/ver4.md](ver4.md)
- [stripv4_runtime.py](../methods/stripv4/stripv4_runtime.py)
- [logs/stripv4](../logs/stripv4)

## Retained run examples

- [stripv4_lora_rotation_20261122_181103_1745014](../logs/stripv4/Meta-Llama-3-8B/arcc/stripv4/stripv4_lora_rotation_20261122_181103_1745014/logging_stripv4.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V4 specification](ver4.md) · [Revision index](revision_index.md) · [Next](ver4.2.md)

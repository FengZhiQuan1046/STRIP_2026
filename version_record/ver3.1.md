# v3.1: Free-LoRA recovery prototype

## Identity and status

Superseded historical design; full implementation snapshot not recovered.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

The earlier V3 allowed a free low-rank LoRA recovery branch after backbone pruning. Such a branch can recreate capacity in directions that were removed, so pruning and recovery cannot be interpreted as selection of only native retained directions. The October 30 specification explicitly replaces this design and rejects its stripv3-v1 exports. Exact historical masks, acceptance thresholds and completed task scores are not recoverable from that statement; they are not borrowed from the new runtime.

## Evidence

- [version_record/ver3.md](ver3.md)
- [version_record/STRIPv3.md](STRIPv3.md)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V3 specification](ver3.md) · [Revision index](revision_index.md) · [Next](ver3.2.md)

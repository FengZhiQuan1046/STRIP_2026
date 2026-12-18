# v5.1: All-matrix sensitivity allocation and matched-budget repair

## Identity and status

Current documented V5 family; reasoning and generation run records survive.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Train LoRA, freeze the adapter, and compress every Q/K/V/O/Up/Down backbone matrix simultaneously. For each matrix require positive retained rank and fewer factor scalars than the dense original. Combine detector activation/output contribution and task-loss sensitivity, compare candidate bases, repair selections at fixed rank, then reduce/reallocate ranks on a nested grid. Rank allocation estimates damage per saved factor byte and validates joint task behavior. Fixed-rank repair exchanges directions without adding an extra recovery adapter. Keep feasible storage–quality points and record best-effort failure when the quality target is missed. The default uses original calibration scores; future recalibration at stalls is a proposal, not another verified implementation. Reasoning and generation are sibling runs of this method, not separately invented minor algorithms.

## Evidence

- [stripv5_runtime.py](../methods/stripv5/stripv5_runtime.py)
- [version_record/ver5.md](ver5.md)
- [logs/stripv5](../logs/stripv5)
- [logs/summaries/stripv5](../logs/summaries/stripv5)

## Retained run examples

- [stripv5_generation_20261123_211206_391089](../logs/stripv5/Meta-Llama-3-8B/natural_question/stripv5/stripv5_generation_20261123_211206_391089/logging_stripv5.log)
- [stripv5_reasoning_20261123_211206_391095](../logs/stripv5/Meta-Llama-3-8B/arcc/stripv5/stripv5_reasoning_20261123_211206_391095/logging_stripv5.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V5 specification](ver5.md) · [Revision index](revision_index.md)

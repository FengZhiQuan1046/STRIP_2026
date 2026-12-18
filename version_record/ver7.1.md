# v7.1: Two-stage DEU pruning during and after LoRA fit

## Identity and status

Current documented V7 family; one reasoning run family verified.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Warm up ordinary LoRA for 100 optimizer updates, then pause and score backbone DEUs using normalized output energy and per-example squared task-loss gate derivatives. Conservatively prune at most 16 projections, 5% per selected projection and 1% globally, accepting at most a 0.5-percentage-point search drop. If needed halve removals; if no nonempty proposal passes, continue intact. Resume the same optimizer/schedule from update 101 with accepted masks fixed, then recalibrate surviving DEUs and prune again after fitting. The early and final prune are two stages of one implemented method, not two separately invented chronological versions. Dense masks alone do not imply storage savings; factorize only where executable storage is smaller.

## Evidence

- [stripv7_runtime.py](../methods/stripv7/stripv7_runtime.py)
- [version_record/ver7.md](ver7.md)
- [logs/stripv7](../logs/stripv7)
- [logs/summaries/stripv7](../logs/summaries/stripv7)

## Retained run examples

- [stripv7_reasoning_20261127_025637_3786384](../logs/stripv7/Meta-Llama-3-8B/arcc/stripv7/stripv7_reasoning_20261127_025637_3786384/logging_stripv7.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V7 specification](ver7.md) · [Revision index](revision_index.md)

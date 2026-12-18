# v4.4: Aligned ranks and DEU accounting

## Identity and status

Historical mib_arc_deu experiment.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Historical hyperparameters now include stripv4_align_rank=32. Record retained DEUs and executable matrix dimensions alongside factor bytes. Count retained components separately from matrix coverage: a candidate can prune only a subset of matrices while leaving the rest dense. The method still selects basis and retained components using calibration statistics and validates complete-model quality; aligned ranks are an execution constraint, not an importance score.

## Evidence

- [logs/summaries/stripv4_reasoning_20261123_150619_3894943.json](../logs/summaries/stripv4_reasoning_20261123_150619_3894943.json)
- [stripv4_runtime.py](../methods/stripv4/stripv4_runtime.py)

## Retained run examples

- [stripv4_mib_arc_deu_20261123_150613_3894943](../logs/stripv4/Meta-Llama-3-8B/arcc/stripv4/stripv4_mib_arc_deu_20261123_150613_3894943/logging_stripv4.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V4 specification](ver4.md) · [Revision index](revision_index.md) · [Previous](ver4.3.md) · [Next](ver4.5.md)

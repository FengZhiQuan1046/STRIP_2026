# v4.7: Generation extension of basis-rotation pruning

## Identity and status

Historical generation launch; latest preserved V4 experiment branch.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Extend the V4 rotation, retention search and physical factorization family to Natural Questions Open, GSM8K and MBPP through the generation entry point. Use generation-appropriate evaluation, not a classification head accuracy. Preserve training/calibration/search isolation and the selected operating-point artifacts. This is an evaluation-domain extension, not evidence that a new compression equation replaced earlier reasoning runs. The base V4 specification remains ver4.md.

## Evidence

- [logs/summaries/stripv4_generation_20261123_182716_65089.json](../logs/summaries/stripv4_generation_20261123_182716_65089.json)
- [stripv4_generation.py](../methods/stripv4/stripv4_generation.py)
- [cmd/stripv4_generation](../cmd/stripv4_generation)
- [version_record/ver4.md](ver4.md)

## Retained run examples

- [stripv4_generation_20261123_182716_65089](../logs/stripv4/Meta-Llama-3-8B/gsm8k/stripv4/stripv4_generation_20261123_182716_65089/logging_stripv4.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V4 specification](ver4.md) · [Revision index](revision_index.md) · [Previous](ver4.6.md)

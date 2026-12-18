# v4.6: Selected operating-point curve

## Identity and status

Historical mib_arc_selected_curve experiment; reporting/selection revision.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Preserve a selected operating point together with its curve. The retained summary identifies this as a follow-up to the broad curve run; do not assume that it introduced a new basis formula. The current reference orders matrices by removed squared-score fraction, tests prefixes of 1/4/16/64/all eligible matrices, and chooses the smallest candidate passing the declared search threshold. Exact historical decisions must be read from their own summary rather than recreated with current defaults.

## Evidence

- [logs/summaries/stripv4_reasoning_20261123_164818_4066372.json](../logs/summaries/stripv4_reasoning_20261123_164818_4066372.json)
- [version_record/ver4.md](ver4.md)

## Retained run examples

- [stripv4_mib_arc_selected_curve_20261123_164811_4066372](../logs/stripv4/Meta-Llama-3-8B/arcc/stripv4/stripv4_mib_arc_selected_curve_20261123_164811_4066372/logging_stripv4.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V4 specification](ver4.md) · [Revision index](revision_index.md) · [Previous](ver4.5.md) · [Next](ver4.7.md)

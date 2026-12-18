# v4.5: Retention/storage curve reporting

## Identity and status

Historical mib_arc_curve experiment; reporting revision.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Report an operating curve rather than only a chosen final point, retaining physical byte accounting and aligned-rank information. Different curve points are separately evaluated representations; they are not intermediate training updates. This run is distinguishable by its retained summary and launch name, while the native/random/LoRA rotation family remains unchanged. Compare like-for-like matrix coverage when interpreting curve differences.

## Evidence

- [logs/summaries/stripv4_reasoning_20261123_155331_3975427.json](../logs/summaries/stripv4_reasoning_20261123_155331_3975427.json)
- [version_record/ver4.md](ver4.md)

## Retained run examples

- [stripv4_mib_arc_curve_20261123_155324_3975427](../logs/stripv4/Meta-Llama-3-8B/arcc/stripv4/stripv4_mib_arc_curve_20261123_155324_3975427/logging_stripv4.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V4 specification](ver4.md) · [Revision index](revision_index.md) · [Previous](ver4.4.md) · [Next](ver4.6.md)

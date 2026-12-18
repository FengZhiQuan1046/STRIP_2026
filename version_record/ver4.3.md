# v4.3: Physical factor-byte / MiB accounting

## Identity and status

Historical mib_arc experiment.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Track executable factor storage rather than equating retained direction percentage with whole-model savings. A rank-k factorization stores k(o+i) scalars before adapters and unchanged weights; eligibility requires a genuine reduction against oi dense scalars. Keep native/random/LoRA basis comparisons and retention candidates. The run name establishes the accounting experiment, but does not independently prove every historical plotting or implementation detail.

## Evidence

- [logs/summaries/stripv4_reasoning_20261122_231935_2340370.json](../logs/summaries/stripv4_reasoning_20261122_231935_2340370.json)
- [version_record/ver4.md](ver4.md)

## Retained run examples

- [stripv4_mib_arc_20261122_231929_2340370](../logs/stripv4/Meta-Llama-3-8B/arcc/stripv4/stripv4_mib_arc_20261122_231929_2340370/logging_stripv4.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V4 specification](ver4.md) · [Revision index](revision_index.md) · [Previous](ver4.2.md) · [Next](ver4.4.md)

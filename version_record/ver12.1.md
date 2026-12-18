# v12.1: One-shot component mixed precision

## Identity and status

Historical experiment; original label: initial one-shot. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Decompose each MLP projection into singular components and assign BF16/INT8/INT4/INT2 precision under a dense-INT4-equivalent storage constraint. Evaluate the assembled model after allocation. Three alternative scoring modes are activation, semantic and sensitivity; they are parallel methods within this revision, not three chronological revisions. Gate, Up and Down have independent component axes. This is factor precision assignment rather than V11 intermediate-channel partitioning.

## Evidence

- [logs/summaries/stripv12/Qwen3-4B/oneshot_initial](../logs/summaries/stripv12/Qwen3-4B/oneshot_initial)
- [version_record/ver12.md](ver12.md)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

The three methods `stripv12_activation`, `stripv12_semantic` and `stripv12_sensitivity` belong to this policy family. Their scoring differs; they are not identical experiments. Historical v12-v4 maps to v12.6 here, and historical v12-v5 maps to v12.7.

[Revision index](revision_index.md) · [Next](ver12.2.md)

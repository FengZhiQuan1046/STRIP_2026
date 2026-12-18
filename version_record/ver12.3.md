# v12.3: Operation-level score tracking

## Identity and status

Historical experiment; original label: progressive_operation_scores_v2. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Record the score following individual precision-lowering operations, rather than retaining only a final model score. This revision changes the visibility of the progressive experiment, including stage/output plotting, and retains the earlier local-budget family. An operation-score curve is not interchangeable with a full-model precision-stage curve. The activation, semantic and sensitivity methods remain alternative selectors.

## Evidence

- [logs/summaries/stripv12/Qwen3-4B/progressive_operation_scores_v2_20261215_045139](../logs/summaries/stripv12/Qwen3-4B/progressive_operation_scores_v2_20261215_045139)
- [logs/launches/stripv12/progressive_operation_scores_v2_20261215_045139_after4b.log](../logs/launches/stripv12/progressive_operation_scores_v2_20261215_045139_after4b.log)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

The three methods `stripv12_activation`, `stripv12_semantic` and `stripv12_sensitivity` belong to this policy family. Their scoring differs; they are not identical experiments. Historical v12-v4 maps to v12.6 here, and historical v12-v5 maps to v12.7.

[Revision index](revision_index.md) · [Previous](ver12.2.md) · [Next](ver12.4.md)

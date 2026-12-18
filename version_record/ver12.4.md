# v12.4: Whole-model precision stages with a storage cap

## Identity and status

Historical experiment; original label: precision_stages_v3. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Fix component assignments from the original teacher, then evaluate complete-model stages 16→8→4→2 under the dense-INT4-equivalent storage constraint. Progression means whole-model precision lowering, not recalibration after every downgrade. Highly aggressive low-bit assignments, including INT2, motivated subsequent count quotas. Do not import the latest equal-thirds policy into this historical run.

## Evidence

- [logs/summaries/stripv12/Qwen3-4B/precision_stages_v3_20261215_050930](../logs/summaries/stripv12/Qwen3-4B/precision_stages_v3_20261215_050930)
- [logs/launches/stripv12/precision_stages_v3_20261215_050930_all_models.log](../logs/launches/stripv12/precision_stages_v3_20261215_050930_all_models.log)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

The three methods `stripv12_activation`, `stripv12_semantic` and `stripv12_sensitivity` belong to this policy family. Their scoring differs; they are not identical experiments. Historical v12-v4 maps to v12.6 here, and historical v12-v5 maps to v12.7.

[Revision index](revision_index.md) · [Previous](ver12.3.md) · [Next](ver12.5.md)

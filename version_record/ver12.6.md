# v12.6: Global equal quarters

## Identity and status

Historical experiment; original label: v12-v4 / global_quarters_v4. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Use global final component counts of 25% BF16, 25% INT8, 25% INT4 and 25% INT2. Downgrades are nested: choose an INT8-eligible set, an INT4 subset and an INT2 subset. Local layer/projection shares adapt rather than each being 25%. Remove the previous storage-cap objective. Count fractions refer to SVD components, not stored bytes. This record preserves the historical v4 label; it does not call that experiment v5.

## Evidence

- [logs/summaries/stripv12/Qwen3-4B/global_quarters_v4_20261215_153014](../logs/summaries/stripv12/Qwen3-4B/global_quarters_v4_20261215_153014)
- [logs/launches/stripv12/global_quarters_v4_20261215_153014_queue.log](../logs/launches/stripv12/global_quarters_v4_20261215_153014_queue.log)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

The three methods `stripv12_activation`, `stripv12_semantic` and `stripv12_sensitivity` belong to this policy family. Their scoring differs; they are not identical experiments. Historical v12-v4 maps to v12.6 here, and historical v12-v5 maps to v12.7.

[Revision index](revision_index.md) · [Previous](ver12.5.md) · [Next](ver12.7.md)

# v12.2: Progressive layerwise component conversion

## Identity and status

Historical experiment; original label: progressive_layerwise. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Replace one-shot execution with layerwise conversion and calibration/reporting under local storage targets. The three component scoring modes remain. Progressive layerwise execution is distinct from the later whole-model 16→8→4→2 schedule: they must not be described as the same form of progression. Historical tensor details require the original run configuration rather than current v12-v5 defaults.

## Evidence

- [logs/summaries/stripv12/Qwen3-4B/progressive_layerwise_20261215_020901](../logs/summaries/stripv12/Qwen3-4B/progressive_layerwise_20261215_020901)
- [logs/launches/stripv12/progressive_layerwise_20261215_020901_after4b.log](../logs/launches/stripv12/progressive_layerwise_20261215_020901_after4b.log)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

The three methods `stripv12_activation`, `stripv12_semantic` and `stripv12_sensitivity` belong to this policy family. Their scoring differs; they are not identical experiments. Historical v12-v4 maps to v12.6 here, and historical v12-v5 maps to v12.7.

[Revision index](revision_index.md) · [Previous](ver12.1.md) · [Next](ver12.3.md)

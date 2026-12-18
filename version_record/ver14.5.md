# v14.5: Hybrid with explicit layer-dimension reporting

## Identity and status

Historical output-protocol revision; compression algorithm unchanged from v14.4. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Add per-layer Q/K/V output widths, O input/output widths, and BF16/INT4 MLP channel counts, plus dimension/compression plots. Restart the campaign to generate these artifacts. The core hybrid v1 allocation and block-error objective are unchanged; this is an output-protocol revision. Qwen3-4B has four completed ratio results in this campaign; 8B includes compressed 0.2/0.4 structures without completed reasoning results in the exported snapshot. Missing scores remain missing.

## Evidence

- [logs/launches/stripv14/v14_qwen3_hybrid_layer_dimensions_20261218_025608](../logs/launches/stripv14/v14_qwen3_hybrid_layer_dimensions_20261218_025608)
- [logs/summaries/stripv14/v14_qwen3_hybrid_layer_dimensions_20261218_025608/v14_csv_index.csv](../logs/summaries/stripv14/v14_qwen3_hybrid_layer_dimensions_20261218_025608/v14_csv_index.csv)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

[Revision index](revision_index.md) · [Previous](ver14.4.md) · [Next](ver14.6.md)

# v11.2: Two coupled MLP branches with global half INT4

## Identity and status

Historical experiment. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Partition original intermediate channels into complete BF16 and INT4 MLP branches. Gate/Up rows and matching Down columns share membership; sum branch outputs and add Down bias once. The global INT4 channel count is half the total across layers, with adaptive per-layer allocation. Format-associated SVD statistics guide channel selection. No intermediate channels or attention heads are removed. Progressive candidate checks use calibration/search/verification data. This replaces the early independent Up/Down ratio search.

## Evidence

- [logs/launches/stripv11/queue_20261214_173407_1552980](../logs/launches/stripv11/queue_20261214_173407_1552980)
- [cmd/stripv11_reasoning/qwen3_4b_8b_14b_gpu1.sh](../cmd/stripv11_reasoning/qwen3_4b_8b_14b_gpu1.sh)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

[Revision index](revision_index.md) · [Previous](ver11.1.md) · [Next](ver11.3.md)

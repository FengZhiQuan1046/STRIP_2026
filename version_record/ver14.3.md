# v14.3: Full-width BF16/INT4 projections

## Identity and status

Historical alternative; algorithm: full_width_mixed_w4a16_v1. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Keep logical attention and MLP widths unchanged and reduce storage through BF16/INT4 projection partitions. Quantized contributions are added within each linear projection; the normal attention forward follows the reconstructed Q/K/V projections. This is not two independent attention softmaxes whose O outputs are added. Gate groups are combined before the nonlinearity. This alternative was tried before returning to structural attention pruning for speed.

## Evidence

- [logs/launches/stripv14/v14_qwen3_fullwidth_bf16_int4_20261218_021841](../logs/launches/stripv14/v14_qwen3_fullwidth_bf16_int4_20261218_021841)
- [stripv14/mixed.py](../methods/stripv14/mixed.py)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

[Revision index](revision_index.md) · [Previous](ver14.2.md) · [Next](ver14.4.md)

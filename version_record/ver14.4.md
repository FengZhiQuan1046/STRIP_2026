# v14.4: Hybrid QK/VO pruning and MLP INT4

## Identity and status

Historical experiment; algorithm: hybrid_qkvo_prune_mlp_w4_v1. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Prune QK and VO dimensions in BF16 and split MLP channels into BF16/INT4 branches. For each attention width pair, quantize enough MLP channels to meet the remaining layer byte target. Rank assembled candidates by normalized block-output error. QK proposals use activation energy of RoPE coordinate pairs; VO uses an output-aware projected subspace. MLP proposals use activation-weighted Down contribution. There is no final full-model teacher-KL objective or the later protected-attention budget.

## Evidence

- [logs/launches/stripv14/v14_qwen3_hybrid_qkvo_prune_mlp_int4_20261218_024901](../logs/launches/stripv14/v14_qwen3_hybrid_qkvo_prune_mlp_int4_20261218_024901)
- [stripv14/hybrid.py](../methods/stripv14/hybrid.py)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

[Revision index](revision_index.md) · [Previous](ver14.3.md) · [Next](ver14.5.md)

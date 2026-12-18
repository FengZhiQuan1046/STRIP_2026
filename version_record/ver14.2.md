# v14.2: Joint progressive structural Attention and MLP

## Identity and status

Historical experiment; algorithm: joint_progressive_block_reconstruction_v2. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Compress one complete layer at a time. Search QK/VO dimensions jointly with a reduced BF16 MLP width under allocated bytes; rank by actual local block-output reconstruction. Recapture inputs after committing the compressed prefix. Both attention and MLP physically lose dimensions. This addresses the earlier attention-first allocation and allows QK/VO to adapt separately.

## Evidence

- [logs/launches/stripv14/v14_qwen3_joint_progressive_gisp_20261218_0155](../logs/launches/stripv14/v14_qwen3_joint_progressive_gisp_20261218_0155)
- [stripv14/progressive.py](../methods/stripv14/progressive.py)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

[Revision index](revision_index.md) · [Previous](ver14.1.md) · [Next](ver14.3.md)

# v14.7: Protected DEU projection and common teacher KL

## Identity and status

Implemented and tested policy; pretrained completion not inferred. Algorithm: hybrid_deu_projection_action_kl_v2. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Propose executable attention coordinates from SVD-DEU projection. The MLP proposal uses DEU importance times relative measured quantization noise. Distinguish deletion-output/map errors from packed-MLP quantization error; select finalists by the smallest incremental original-teacher response KL. Saved MiB is not a ranking divisor. Protect attention with per-layer width bounds and a global allowance determined by MLP capacity plus a small attention margin. The no-byte-normalization verification records this objective; it must not be confused with the newer direct-output-error MLP proposal.

## Evidence

- [logs/verification/stripv14/deu_projection_no_byte_normalization.log](../logs/verification/stripv14/deu_projection_no_byte_normalization.log)
- [logs/verification/stripv14/deu_projection_action_kl_final_smoke.log](../logs/verification/stripv14/deu_projection_action_kl_final_smoke.log)
- [stripv14/deu_projection.py](../methods/stripv14/deu_projection.py)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

[Revision index](revision_index.md) · [Previous](ver14.6.md) · [Next](ver14.8.md)

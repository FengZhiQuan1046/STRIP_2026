# Algorithm implementations

Each `stripvN/` directory owns that version's implementation. Root-level `run_*.py` files remain the public executable entry points; `cmd/` owns experiment orchestration.

- V3–V10: adaptation, structural pruning and packed-precision experiments.
- V11: channel-coupled BF16/INT4 MLP splitting.
- V12: progressive SVD-component precision allocation and reporting.
- V13: dedicated GISP evaluation, method integration and attention-group extension.
- [V14](stripv14/README.md): joint structural attention and MLP mixed precision with measured action losses.
- V15: MLP-only BF16/INT2 channel allocation with original-teacher KL selection; Attention stays BF16.


- [V15.4](stripv15_4/README.md): target-conditioned soft lower/upper quantization bounds, adaptive count redistribution and fixed whole-model bytes.
- [V15.5](stripv15_5/README.md): uniform layer counts with current-model likelihoods, gradients and DEU importance recomputed before every quantization round.
- [V16](stripv16/README.md): implemented V15.5 importance extension to Attention QK/VO, using shared model passes, cached analytic perturbations and exact uniform-allocation bytes.
- [Affine binary prototype](affine_binary/README.md): separately retained binary scale-plus-offset implementation; superseded V15.6 draft, with no pretrained campaign.
- [GISP pruning](gisp_pruning/README.md): original upstream global scores and zero-masking pruning with native Qwen3 compatibility, without quantization.

Use explicit package imports, for example `from methods.stripv11.stripv11_runtime import run` or `from methods.stripv14.runtime import CompressionSettings`. This directory contains implementation code; predictions, logs and array artifacts belong in the repository's existing result directories.

[Version history](../version_record/revision_index.md) · [Repository layout](../docs/repository_layout.md)

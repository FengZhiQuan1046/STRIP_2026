# Algorithm implementations

Each `stripvN/` directory owns that version's implementation. Root-level `run_*.py` files remain the public executable entry points; `cmd/` owns experiment orchestration.

- V3–V10: adaptation, structural pruning and packed-precision experiments.
- V11: channel-coupled BF16/INT4 MLP splitting.
- V12: progressive SVD-component precision allocation and reporting.
- V13: dedicated GISP evaluation, method integration and attention-group extension.
- [V14](stripv14/README.md): joint structural attention and MLP mixed precision with measured action losses.
- V15: MLP-only BF16/INT2 channel allocation with original-teacher KL selection; Attention stays BF16.

Use explicit package imports, for example `from methods.stripv11.stripv11_runtime import run` or `from methods.stripv14.runtime import CompressionSettings`. This directory contains implementation code; predictions, logs and array artifacts belong in the repository's existing result directories.

[Version history](../version_record/revision_index.md) · [Repository layout](../docs/repository_layout.md)

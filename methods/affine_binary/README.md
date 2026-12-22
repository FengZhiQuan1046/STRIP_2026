# Affine binary prototype affine binary MLP weights

Independent V15.5 extension with a stored weight bias per group. Every selected Gate/Up/Down group stores one-bit signs, one FP32 mean-weight offset and one FP32 mean-absolute-centered-weight scale. Reconstruction is `offset + scale * sign`; padding is excluded from metadata estimation. A full group of 64 weights costs 16 bytes: **2 effective bits/weight**, before padding and membership overhead.

Keep uniform selected counts per layer, 32 current-student importance refresh rounds, Qwen/Qwen3-4B, task-specific training calibration, and whole-model saving targets 0.2/0.3/0.4/0.5. Scores use the affine quantizer for all perturbations. Exact byte scans include scales, offsets, padding and original indices. No soft bounds or weight/scale/offset training are introduced. Native packed CUDA forward and frozen input gradients both reconstruct affine weights.

`lowbit.py` owns mixed MLP assembly and strict format-aware checkpoint loading. `scores.py` owns affine perturbation scoring; `scoring.py` refreshes actual current-student measurements. `runtime.py` commits uniform-count nested selections. The public entry is `run_affine_binary.py`; launcher: `cmd/affine_binary_reasoning/run_1bit.sh`. Start experiments in tmux. No current experiment is changed by implementing this version.

Save and validate `quantization_format=affine_binary_fp32_scale_offset_v1`. Symmetric-binary checkpoints and scores are incompatible. Latest-round state uses `affine_binary_state`; retain every offset and the native FP32 RoPE buffers.

```bash
python -m unittest tests.test_affine_binary -v
RUN_AFFINE_BINARY_CUDA_TEST=1 CUDA_VISIBLE_DEVICES=0 python -m unittest tests.test_affine_binary -v
bash cmd/affine_binary_reasoning/run_1bit.sh --run RUN_ID
```

The full standalone specification and symbol definitions are in `docs/archive/v15_6_affine_binary_spec.md`. No pretrained accuracy improvement is claimed.

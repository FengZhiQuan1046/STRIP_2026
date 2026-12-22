# V16: Attention extension of V15.5

Status: implemented and verified by seven focused CPU/CUDA tests. The full standalone method is in `version_record/ver16.md`. No completed pretrained accuracy result is assumed by those tests.

Preserve V15.5's three-term importance score: output error, DEU-weighted output error and gradient-direction error. Use original Down SVD factors for MLP and original O SVD factors for Attention. Refresh both modules' current activations, gradients and DEU relevance in the same existing model passes.

Add GQA-compatible QK/VO coordinate candidates with symmetric group-64 binary weights and FP32 scales. Estimate candidate effects with cached arithmetic and analytic q/k norm/softmax directional derivatives; do not add candidate forwards or backwards. QK finite-change perturbations remain approximate. Keep uniform counts across layers and use the explicit fixed family-progress policy and exact deployed byte scan defined in the specification.

The earlier group-bias implementation is preserved under `methods/affine_binary/` and `run_affine_binary.py`. Its tests and checkpoints belong to that separate prototype.

`statistics.py` captures both modules with measured model-call counts and original Down/O SVD bases. `attention.py` contracts cached QK/VO perturbations through O Gram/DEU matrices. `lowbit.py` retains native attention with mixed row/column projections; `allocation.py` accounts for exact packed bytes and every index buffer. `runtime.py` commits nested uniform masks and supports recovery from `latest_round.pt`. The public entry is `run_stripv16.py` and the GPU1 launcher is `cmd/stripv16_reasoning/run_1bit.sh`.

Defaults: Qwen/Qwen3-4B; symmetric binary weights without offsets; 64,000 training-side tokens per task; eight tasks; savings 0.2/0.3/0.4/0.5; 32 rounds; rank 128; seed 0. Local cached score batches use at most eight options and 2048 key tokens. Original-teacher KL remains a diagnostic. Quality flags cover the inherited MLP error check, not an Attention quality guarantee. Only ARC-C allocation figures are exported, without an initial-allocation panel.

```bash
RUN_V16_CUDA_TEST=1 CUDA_VISIBLE_DEVICES=1 python -m unittest tests.test_stripv16 -v
bash cmd/stripv16_reasoning/run_1bit.sh --run RUN_ID
```

Start production runs in tmux. Results/predictions use `outputs/stripv16_1bit/`; statistics and memberships use `npz_artifacts/stripv16_1bit/`; progress/source snapshots use `logs/summaries/stripv16_1bit/`; live English reports use `docs/reports/RUN_ID.md`. Resume with the same arguments plus `--resume`; source and calibration fingerprints must match. Checkpoints explicitly identify `v16_symmetric_binary_gqa_qkvo_v1`, retain native FP32 RoPE buffers and are strictly reloaded before official evaluation.

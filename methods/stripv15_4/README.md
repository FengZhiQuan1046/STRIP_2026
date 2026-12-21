# V15.4 target-conditioned soft bounds

This version retains V15.3 task/DEU scores and normalization. It converts each requested whole-model storage saving into an exact-byte analytic reference, derives a preferred MLP quantization band around its implied neuron fraction, and redistributes 64-neuron blocks using score risk plus a squared-hinge penalty. Every transfer preserves the same registered byte budget. Soft bounds are preferences; deviations are penalized and reported.

Default alpha is 0.25 and eta is 1. The count solver accepts at most 64 improving paired transfers. Subsequent full-student KL repair must decrease both raw teacher-choice KL and the soft-penalized normalized KL objective, at unchanged bytes. Students are constructed from original BF16 weights and current dataset scores. No previous-version checkpoint or membership initializes this method.

- `allocation.py`: Target conversion, dynamic bands, penalties, exact-byte count solver.
- `runtime.py`: Packed construction, fit screening, regularized KL repair and checks.
- `data.py`, `scoring.py`: Unchanged calibration/score protocol.
- `plotting.py`: ARC-C-only single-panel counts and soft-range guides.
- `run_stripv15_4.py`: Full reasoning campaign, verified checkpoint reload, live English tables.

Launch through tmux on physical GPU 0:

```bash
bash cmd/stripv15_4_reasoning/run_1bit.sh --run RUN_ID --statistics-run v15_2_1bit_qwen3_4b_gpu0_20261220_224900
```

Defaults cover all eight reasoning datasets and requested savings 0.2/0.3/0.4/0.5, with target-first official evaluation followed by all seven transfer datasets. Compatible original-teacher and raw-score caches may be reused after source fingerprints, complete manifests/tensors, and model revision checks. Memberships, target bounds, allocations and checkpoints are always recomputed.

Outputs use the `stripv15_4_1bit` family, with dynamic reports under `docs/reports/`. Save exact initial/final memberships, count-transfer traces, bounds, penalties and actual bytes. Native FP32 RoPE runtime buffers are preserved. Read `version_record/ver15.4.md` for the full equations and symbol definitions.

```bash
python -m unittest tests.test_stripv15_4 -v
```

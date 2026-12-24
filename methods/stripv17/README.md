# V17: INT4 initialization and progressive INT1 selection

Implemented method: `version_record/ver17.md`. Quantize Gate/Up/Down/Q/K/V/O weights to signed symmetric INT4, then convert nested MLP/QK/VO selections to INT1 over 32 rounds. Embeddings, tied LM head, norms, activations and native runtime precision are preserved. Both precision branches are packed directly from original BF16 masters; no duplicate full INT4 model is retained in deployment.

Default targets are nominal average bits over eligible decoder weights: `--avg-bits 3 2 --budget-mode nominal_quantized`. They correspond to approximately one third and two thirds binary scalar weights. Report effective model bits separately, including FP32 scales, padding, all membership indices and protected state. Full-geometry audits predict nominal averages 2.999949 and 1.999899, with effective model bits approximately 4.722118 and 3.819941. These are storage calculations, not accuracy results.

`lowbit.py` owns real INT4/INT1 MLP/projection wrappers, native GQA installation, protected-state hashes and strict reload. INT4 reuses the project's signed -7 through 7 nibble representation and dynamic-M packed kernel; INT1 reuses the group-64 binary kernel. `autograd.py` supplies frozen input derivatives for both formats without retaining full dequantized weights across the model forward. `statistics.py` captures current activations, margin gradients and DEU relevance in the existing shared passes. `mlp.py` and `attention.py` score current INT4-to-INT1 transitions with output error plus DEU-weighted error, without a separate gradient-direction term. `allocation.py` controls uniform common-progress nominal/effective budgets. `runtime.py` preserves nested masks, exact bytes and round recovery.

The individual-candidate Down/O proxy does not fully include old INT1 or complementary INT4 regrouping. QK uses a first-order norm/RoPE/softmax approximation. The next round measures the actual packed student, but these limitations remain. No scale/weight training, joint-package optimizer, soft layer bounds or candidate model forwards are introduced.

```bash
CUDA_VISIBLE_DEVICES=1 RUN_V17_CUDA_TEST=1 /workspace/P78123011/miniconda3/envs/py31014/bin/python -m unittest tests.test_stripv17 -v
CUDA_VISIBLE_DEVICES=1 bash cmd/stripv17_reasoning/run_int4_int1.sh --run RUN_ID --avg-bits 3 2 --budget-mode nominal_quantized
```

Launch production in tmux. Default backbone is Qwen/Qwen3-4B, with eight reasoning calibration tasks, 64,000 tokens per task, original rank-128 Down/O factors and seed 0. Evaluate and retain the shared all-INT4 baseline, then target-task scores and cross-task transfer for each independent task/target model. Source/data hashes, round state and full metric arrays are retained. Exact reload outputs, bytes, protected tensors, nominal precision and teacher KL are checked before final official evaluation. Only ARC-C final allocation figures are exported.

`run_stripv17.py` writes live English reports in `docs/reports/`, source/progress records in `logs/summaries/stripv17_int4_int1/`, numeric artifacts in `npz_artifacts/stripv17_int4_int1/`, and packed models/predictions in `outputs/stripv17_int4_int1/`. Resume with identical arguments plus `--resume`; fingerprints must match. Validation records are in `logs/verification/stripv17/`. Seven CPU/CUDA checks cover byte curves, both kernels/derivatives, explicit scores, 3/2-bit targets, shared-pass counts, committed-round recovery and exact all-INT4/mixed reload. Both complete 32-round real-model geometry schedules passed.

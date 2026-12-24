# V16.2: Two-Term V16 Ablation

Based directly on V16, retain Output Squared Error and DEU-Weighted Error for MLP, QK, and VO. Remove Gradient-Direction Error from every candidate score:

$$
S=B+dE.
$$

Task gradients and backward passes remain necessary to refresh DEU relevance. The new scorers do not calculate or save `direct`; metadata records `lambda_deu=1` and `mu_gradient=0`.

Everything else follows V16: shared current-student passes, original Down/O SVD bases, analytic QK and bilinear VO proxies, uniform common-progress family counts, exact packed bytes, nested masks, group-64 symmetric binary weights, and diagnostic-only teacher KL. No V16.1 adaptive allocation is used.

Specification: [`version_record/ver16.2.md`](../../version_record/ver16.2.md). Validation on 2026-12-24 passed all 10 V16.2/V16 CPU checks and the additional V16.2 CUDA packed-execution/reload check.

```bash
python -m unittest tests.test_stripv16_2 tests.test_stripv16 -v
CUDA_VISIBLE_DEVICES=0 bash cmd/stripv16_2_reasoning/run_1bit.sh --run RUN_ID
```

Launch production campaigns in tmux. The launcher honors `CUDA_VISIBLE_DEVICES` and defaults to GPU1 if unset. Defaults match V16: eight tasks, 0.2/0.3/0.4/0.5 whole-model savings, 32 rounds, rank 128, and seed 0.

Artifacts use the separate `stripv16_2_1bit` family. Checkpoints retain V16's deployed tensor format but require the V16.2 algorithm identity; recovery uses `v16_2_state`. Resume with identical arguments plus `--resume`. Reports and figures identify V16.2 and its two-term score. Functional tests do not establish pretrained accuracy.

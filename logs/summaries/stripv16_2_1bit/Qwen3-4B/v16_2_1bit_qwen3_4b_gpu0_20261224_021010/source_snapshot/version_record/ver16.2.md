# STRIPv16.2: V16 Output and DEU Error Ablation

## 1. Scope and baseline

V16.2 is based directly on [V16](ver16.md). Its only algorithmic change is removing Gradient-Direction Error from the importance score for all three candidate families: MLP, QK, and VO.

Retain Output Squared Error and DEU-Weighted Error, including V16's hidden-width multiplier. Keep V16's uniform counts across layers, common MLP/QK/VO progress, symmetric group-64 binary representation, current-student refresh schedule, cached attention perturbations, and exact whole-model byte accounting.

The implementation does not use V16.1's adaptive joint-package allocation, per-layer budget redistribution, or joint package costs. V16 and V16.1 implementations and experiments remain separate.

Algorithm identity: `v16_2_currentstate_mlp_qkvo_binary_shared_pass_uniform_output_deu_v1`.

No pretrained accuracy improvement is claimed by creating this ablation. Functional validation does not establish task accuracy or production speedup.

## 2. Two-term importance score

For candidate family $f\in\{\mathrm{MLP},\mathrm{QK},\mathrm{VO}\}$, layer $\ell$, candidate $j$, and refresh round $t$, let $\delta y_{\ell f j}^{(t)}$ be V16's cached candidate output-perturbation proxy on current-student inputs.

Output Squared Error:

$$
B_{\ell f j}^{(t)}=\mathbb E_F[\|\delta y_{\ell f j}^{(t)}\|_2^2].
$$

DEU-Weighted Error:

$$
E_{\ell f j}^{(t)}=\mathbb E_F\left[\sum_{i=1}^{r}\bar a_{\ell f i}^{(t)}(u_{\ell f i}^{\mathsf T}\delta y_{\ell f j}^{(t)})^2\right].
$$

V16.2 score:

$$
S_{\ell f j}^{(t)}=B_{\ell f j}^{(t)}+d_\ell E_{\ell f j}^{(t)}.
$$

Here $\mathbb E_F$ is the uniform average over the existing single sampled position per fit option, and $d_\ell$ is the module output width (2560 for Qwen3-4B). Lower scores are preferred within each layer and family. Exact ties use original indices.

Relative to V16's score, the DEU coefficient remains one and the gradient-direction coefficient becomes zero:

$$
S_{\ell f j}^{\mathrm{V16}}=B_{\ell f j}+d_\ell E_{\ell f j}+T_{\ell f j},\qquad S_{\ell f j}^{\mathrm{V16.2}}=B_{\ell f j}+d_\ell E_{\ell f j},\qquad \lambda=1,\quad\mu=0.
$$

The removed term is:

$$
T_{\ell f j}^{(t)}=\mathbb E_F\left[\frac{((g_{\ell f}^{(t)})^{\mathsf T}\delta y_{\ell f j}^{(t)})^2}{\max(\|g_{\ell f}^{(t)}\|_2^2,10^{-30})}\right].
$$

V16.2 scorers do not compute this term and do not emit a `direct` component. Saved score arrays contain `base`, `spectral`, `score`, and `relevance`. Normalization metadata explicitly records `method=v16_2_output_deu_two_term`, `lambda_deu=1`, and `mu_gradient=0`.

## 3. Gradients remain necessary for DEU relevance

Removing Gradient-Direction Error does not remove task gradients or backward passes. They still determine DEU relevance on the actual current student.

Use the original Down SVD for MLP and original O SVD for Attention. The bases remain fixed; current activations and gradients are refreshed:

$$
D_{\ell f}\approx\sum_{i=1}^{r}\sigma_{\ell f i}u_{\ell f i}v_{\ell f i}^{\mathsf T},\qquad a_{\ell f i}^{(t)}=\mathbb E_F\left[\left|\sigma_{\ell f i}(v_{\ell f i}^{\mathsf T}z_{\ell f}^{(t)})(u_{\ell f i}^{\mathsf T}g_{\ell f}^{(t)})\right|\right].
$$

$$
\bar a_{\ell f i}^{(t)}=\frac{a_{\ell f i}^{(t)}}{\max(\sum_q a_{\ell f q}^{(t)},10^{-30})}.
$$

The complete-option current-student gold-margin objective, option coefficients, sampled positions, and frozen packed input-gradient wrappers are unchanged from V16. Shared statistics continue to retain gradient fingerprints for auditing.

For $N_F$ fit options, every importance refresh retains the same model-pass counts:

$$
N_{\mathrm{forward}}=2N_F,\qquad N_{\mathrm{backward}}=N_F.
$$

There are no candidate model forwards or additional backwards. Removing the direct score term reduces local score arithmetic, but does not justify a claim of fewer whole-model passes.

## 4. Unchanged V16 behavior

- Preserve the complete-question fit/selection split, up to 64,000 training-side calibration tokens per task, one deterministic sampled answer-prediction position per fit option, and seed 0.
- Retain original rank-128 Down/O SVD factors with up to 16 oversampling directions and two power iterations.
- Use the existing MLP full-original-order Down grouping proxy.
- Use the same analytic first-order q/k norm, RoPE, and softmax perturbations for QK, and the same cached bilinear VO proxy.
- Keep native GQA geometry, projection dimensions, Attention objects, q/k normalization, RoPE, causal attention, and SDPA.
- Preserve symmetric binary group-64 weights, FP32 scales, zero padding, BF16 activations and unselected weights, and original-master repacking of changed branches.
- Allocate uniform per-family counts across layers through V16's exact common-progress storage scan. Scores select identities only.
- Use 32 linear whole-model saving rounds by default, with final targets 0.20, 0.30, 0.40, and 0.50 and oversaving tolerance 0.005.
- Keep nested masks; no restoration, global adaptive allocation, soft bounds, scale fitting, or parameter training.
- Monitor original-teacher choice KL without using it as an acceptance gate. Quality flags retain the MLP-only output-error diagnostic.
- Start each task/target from fresh BF16 weights; official evaluation never determines masks.

These retained approximations and policies mean improved accuracy is an experimental question.

## 5. Implementation and artifacts

| Component | Location |
| --- | --- |
| Two-term MLP score | `methods/stripv16_2/mlp.py` |
| Two-term QK/VO score | `methods/stripv16_2/attention.py` |
| Shared refresh integration | `methods/stripv16_2/scoring.py` |
| Uniform compression and recovery | `methods/stripv16_2/runtime.py` |
| Public entry | `run_stripv16_2.py` |
| Launcher | `cmd/stripv16_2_reasoning/run_1bit.sh` |
| Functional tests | `tests/test_stripv16_2.py` |

The V16 data, shared statistics, and allocation implementations are explicitly reused. The quantization wire format remains `v16_symmetric_binary_gqa_qkvo_v1`, including existing `v16_*` registered membership-buffer names, because the deployed representation is unchanged. The V16.2 checkpoint loader additionally requires the V16.2 algorithm identity. Committed-round recovery uses `v16_2_state` and source fingerprints; V16 or V16.1 runs cannot be resumed as this ablation.

Use separate `stripv16_2_1bit` roots under `outputs/`, `npz_artifacts/`, and `logs/summaries/`. Reports are generated in English at `docs/reports/RUN_ID.md`; allocation figures are labeled V16.2. Source snapshots include both the new package and reused V16 dependencies.

The launcher defaults to GPU1 when `CUDA_VISIBLE_DEVICES` is unset and honors an explicitly selected device. Production campaigns should run in tmux.

```bash
CUDA_VISIBLE_DEVICES=0 bash cmd/stripv16_2_reasoning/run_1bit.sh --run RUN_ID
```

Resume with the identical run/configuration plus `--resume`. Final packed checkpoints are reloaded before official evaluation, with exact probe outputs, protected tensors, native runtime buffers, registered bytes, teacher KL, and serialized storage verified as in V16.

## 6. Validation

Verified on 2026-12-24: all 10 CPU checks across V16.2 and V16 passed, and the additional V16.2 CUDA packed-execution/reload check passed on GPU0. The new CLI help, launcher shell syntax, and tracked diff whitespace checks also passed. No production campaign was launched.

Run the focused ablation tests and the unchanged V16 regression tests:

```bash
python -m unittest tests.test_stripv16_2 tests.test_stripv16 -v
```

The focused tests verify exact agreement with V16's retained `base` and `spectral` components for MLP/QK/VO, comparison with explicit Attention output perturbations, absence of the direct component, unchanged relevance and gradient fingerprints on the same student, unchanged model-pass counts and uniform allocation counts, zero-relevance handling, two-round budgets, interrupted recovery, strict checkpoint identity, and exact reload outputs.

An optional small-model CUDA test exercises actual packed execution and checkpoint reload:

```bash
RUN_V16_2_CUDA_TEST=1 CUDA_VISIBLE_DEVICES=0 python -m unittest tests.test_stripv16_2 -v
```

No pretrained experiment is launched by the test command.

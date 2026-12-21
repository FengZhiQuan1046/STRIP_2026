# STRIPv15.4 1-bit dataset-conditioned reasoning experiment

Status: stopped_by_user

Backbone: Qwen/Qwen3-4B. GPU: 0. Global task/DEU-ranked MLP INT1/BF16 allocation. Attention and activations remain BF16.

Current calibration task: arcc. Current whole-model saving target: 0.3.
Latest progress: {"event": "evaluate_task", "calibration_task": "arcc", "saving": 0.3, "evaluation_task": "hellaswag", "time": "2026-12-21 01:38:07"}

## Target-task results

| Calibration task | Requested saving | Actual saving | Accuracy | Accuracy normalized | Quality diagnostic | State |
| --- | --- | --- | --- | --- | --- | --- |
| arcc | 0.20 | 0.20016433770590303 | 0.3225255972696246 | 0.3412969283276451 | False | complete |
| arcc | 0.30 | 0.30018640017975196 | 0.2022184300341297 | 0.24744027303754265 | False | evaluating |
| arcc | 0.40 |  |  |  |  | pending |
| arcc | 0.50 |  |  |  |  | pending |
| arce | 0.20 |  |  |  |  | pending |
| arce | 0.30 |  |  |  |  | pending |
| arce | 0.40 |  |  |  |  | pending |
| arce | 0.50 |  |  |  |  | pending |
| boolq | 0.20 |  |  |  |  | pending |
| boolq | 0.30 |  |  |  |  | pending |
| boolq | 0.40 |  |  |  |  | pending |
| boolq | 0.50 |  |  |  |  | pending |
| hellaswag | 0.20 |  |  |  |  | pending |
| hellaswag | 0.30 |  |  |  |  | pending |
| hellaswag | 0.40 |  |  |  |  | pending |
| hellaswag | 0.50 |  |  |  |  | pending |
| obqa | 0.20 |  |  |  |  | pending |
| obqa | 0.30 |  |  |  |  | pending |
| obqa | 0.40 |  |  |  |  | pending |
| obqa | 0.50 |  |  |  |  | pending |
| piqa | 0.20 |  |  |  |  | pending |
| piqa | 0.30 |  |  |  |  | pending |
| piqa | 0.40 |  |  |  |  | pending |
| piqa | 0.50 |  |  |  |  | pending |
| siqa | 0.20 |  |  |  |  | pending |
| siqa | 0.30 |  |  |  |  | pending |
| siqa | 0.40 |  |  |  |  | pending |
| siqa | 0.50 |  |  |  |  | pending |
| winogrande | 0.20 |  |  |  |  | pending |
| winogrande | 0.30 |  |  |  |  | pending |
| winogrande | 0.40 |  |  |  |  | pending |
| winogrande | 0.50 |  |  |  |  | pending |

## Transfer results

| Calibration task | Saving | Evaluation task | Accuracy | Accuracy normalized |
| --- | --- | --- | --- | --- |
| arcc | 0.2 | arce | 0.6578282828282829 | 0.6081649831649831 |
| arcc | 0.2 | boolq | 0.5131498470948013 |  |
| arcc | 0.2 | hellaswag | 0.29187412865962953 | 0.3217486556462856 |
| arcc | 0.2 | obqa | 0.222 | 0.322 |
| arcc | 0.2 | piqa | 0.6039173014145811 | 0.6071817192600653 |
| arcc | 0.2 | siqa | 0.3577277379733879 |  |
| arcc | 0.2 | winogrande | 0.5390686661404893 |  |
| arcc | 0.3 | arce | 0.2601010101010101 | 0.27230639730639733 |
| arcc | 0.3 | boolq | 0.3804281345565749 |  |

## Allocation diagnostics

| Calibration task | Saving | Initial KL | Final KL | Accepted exchanges | Plot |
| --- | --- | --- | --- | --- | --- |
| arcc | 0.2 | 1.2032254600461343 | 1.1149995206379526 | 1 | [Allocation](../../npz_artifacts/stripv15_4_1bit/Qwen3-4B/v15_4_softbounds_1bit_qwen3_4b_gpu0_20261221_004913/arcc/save_0.2/figures/allocation.md) |
| arcc | 0.3 | 3.7993845259191024 | 3.7819431536349644 | 2 | [Allocation](../../npz_artifacts/stripv15_4_1bit/Qwen3-4B/v15_4_softbounds_1bit_qwen3_4b_gpu0_20261221_004913/arcc/save_0.3/figures/allocation.md) |

## Protocol

64,000 training-side calibration tokens per task; identical complete-question fit/selection split to V15.1; up to 64 held-out option sequences for full-student teacher KL. Eight uniform causal token positions per fit option, shared across all layers. Full-question negative-margin gradients; signed perturbations summed across question options before squaring. Rank-128 Down SVD with 16 oversampling vectors, two power iterations, seed 0. V15.3 task/DEU scores and layer/global normalization are unchanged. Compute an exact-byte analytic reference separately for each requested saving target. Its MLP low-bit fraction determines soft lower/upper bounds using alpha=0.25. Redistribute 64-neuron blocks globally using score risk plus eta=1 squared-hinge penalties, at exactly fixed whole-model bytes. No prior-version memberships initialize the model. KL repair retains the same budget and accepts only raw KL reduction above 1e-6 nats AND reduction of the soft-penalized normalized KL objective. No refitting. Each target starts from fresh BF16 weights. Initial/final assignments, repair proposals and source snapshots are retained.

Targets are whole-model storage savings, not selected-weight fractions. Storage includes registered channel-index buffers. Serialized checkpoint sizes are checked separately against the requested whole-model saving tolerance. Pending, failed, or incomplete entries are not results. Cross-task scores do not select masks.

Quantization: one sign bit per weight; eight codes per byte; one FP32 mean-absolute-weight scale per group of 64 input weights; reconstruction levels are -scale and +scale. All-zero groups reconstruct to zero. Padding and scales are included in storage. Channel scores and selected Down-column groups are recomputed for 1-bit; no INT2 mask is reused.

Soft-bound parameters: alpha=0.25, eta=1.0; count-solver accepted-transfer cap=64. Bounds depend on the requested total saving and exact quantization storage. Only ARC-C allocation figures are generated.

## Target-conditioned bounds

| Calibration task | Target | Soft lower MLP fraction | Soft upper MLP fraction | Count transfers | Final soft penalty |
| --- | --- | --- | --- | --- | --- |
| arcc | 0.2 | 0.24794407894736842 | 0.4132401315789474 | 64 | 6.73800703502925e-05 |
| arcc | 0.3 | 0.37176192434210525 | 0.619603207236842 | 64 | 0.00010819765905032052 |

Compatible original-teacher and raw-score cache source: `v15_2_1bit_qwen3_4b_gpu0_20261220_224900`. Calibration manifests, token tensors, model revision and extraction-source fingerprints are checked before reuse. V15.4 scores and masks are recomputed; source memberships and official scores do not select the new student.

Stopped at 2026-12-21T01:45:52.967124+08:00 at user request. Replaced by V15.5 run `v15_5_1bit_qwen3_4b_gpu0_20261221_014552` on GPU0. Completed results are retained; pending evaluations were interrupted.

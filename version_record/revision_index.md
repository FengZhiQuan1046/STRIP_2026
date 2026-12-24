# V3–V17 revision index

Decimal IDs below are retrospective documentation IDs. They do not rename historical runs, CLI modes, algorithm IDs, or results. Order follows the evidenced method/protocol evolution; related branches can coexist. A launch record does not prove completion. Retries, seeds and GPU changes with unchanged behavior share a revision. Deleted or incompletely preserved prototypes are labeled explicitly.

V11–V14 current specifications: [v11.4](ver11.4.md), [v12.7](ver12.7.md), [v13.3](ver13.3.md), [v14.10](ver14.10.md).

V15 is an [MLP-only BF16/INT2 method](ver15.md). Its implementation passed small-model checks; pretrained Qwen3-4B results are still pending.

V3–V10 base documents retain their original scope. In particular `ver6.md` describes the original LoRA branch, while `ver6.7.md` records the later pure-prompt layer-order branch; these must not be merged. New V3–V10 minor records are written in English even where the original base specification is in Chinese.

## V3

| ID | Change | Evidence/status |
|---|---|---|
| [v3.1](ver3.1.md) | Free-LoRA recovery prototype | Superseded historical design; full implementation snapshot not recovered. |
| [v3.2](ver3.2.md) | Native spectral gains, FP32 SVD and latent KV compression | Implemented reference; preserved FP32-SVD launch logs. |
| [v3.3](ver3.3.md) | Task-gradient gain selection and proxy screening | Preserved taskgrad_fp32_proxy run family; optional branch, not the current CLI default. |

## V4

| ID | Change | Evidence/status |
|---|---|---|
| [v4.1](ver4.1.md) | LoRA-guided basis rotation | Historical lora_rotation launch family. |
| [v4.2](ver4.2.md) | Explicit search split and quality-constrained selection | Historical second lora_rotation launch; search parameters retained. |
| [v4.3](ver4.3.md) | Physical factor-byte / MiB accounting | Historical mib_arc experiment. |
| [v4.4](ver4.4.md) | Aligned ranks and DEU accounting | Historical mib_arc_deu experiment. |
| [v4.5](ver4.5.md) | Retention/storage curve reporting | Historical mib_arc_curve experiment; reporting revision. |
| [v4.6](ver4.6.md) | Selected operating-point curve | Historical mib_arc_selected_curve experiment; reporting/selection revision. |
| [v4.7](ver4.7.md) | Generation extension of basis-rotation pruning | Historical generation launch; latest preserved V4 experiment branch. |

## V5

| ID | Change | Evidence/status |
|---|---|---|
| [v5.1](ver5.1.md) | All-matrix sensitivity allocation and matched-budget repair | Current documented V5 family; reasoning and generation run records survive. |

## V6

| ID | Change | Evidence/status |
|---|---|---|
| [v6.1](ver6.1.md) | Iterative 16-matrix pruning with frozen LoRA | Original V6 family; backbone launch retained. |
| [v6.2](ver6.2.md) | Projection-mix and cumulative pruning reporting | Historical projection_mix launch; output revision. |
| [v6.3](ver6.3.md) | Qwen3-4B matched prompt/response reasoning data | Historical matched_v2 experiment; input-protocol revision. |
| [v6.4](ver6.4.md) | Qwen3 generation experiment | Historical nlg_v1 launch; same pruning family. |
| [v6.5](ver6.5.md) | Learned soft-prompt adaptation instead of LoRA | Implemented stripv6_prompt branch with reasoning/generation launches. |
| [v6.6](ver6.6.md) | Stable soft-prompt training controls | Historical stable_v2 soft-prompt run family. |
| [v6.7](ver6.7.md) | Layer-order pruning with frozen pretrained answer scoring | Latest implemented V6 branch; stripv6_layer pure_prompt run retained. |

## V7

| ID | Change | Evidence/status |
|---|---|---|
| [v7.1](ver7.1.md) | Two-stage DEU pruning during and after LoRA fit | Current documented V7 family; one reasoning run family verified. |

## V8

| ID | Change | Evidence/status |
|---|---|---|
| [v8.1](ver8.1.md) | Early memory-planning experiments and legacy attention scope | Historical overhead/planning family; superseded scope. |
| [v8.2](ver8.2.md) | Packed FP8 Up/Down and two-lane BF16 execution | Implemented reasoning compression family; FP8/BF16 run retained. |
| [v8.3](ver8.3.md) | Generation extension and rank-16 fitting | Historical generation_fp8_bf16 and generation_fp8_bf16_r16 launches. |
| [v8.4](ver8.4.md) | Generation BF16 fit only without pruning or FP8 replacement | Implemented generation entry behavior; no_pruning run retained. |
| [v8.5](ver8.5.md) | MBPP prompt correction in fit-only generation | Historical mbpp_promptfix_r16_no_pruning experiment; input revision. |
| [v8.6](ver8.6.md) | Explicit overhead scopes and isolated legacy controls | Current documented overhead interpretation; output/accounting revision. |

## V9

| ID | Change | Evidence/status |
|---|---|---|
| [v9.1](ver9.1.md) | Shared-exponent Gate/Up/Down quantization runtime | Implemented callable compression path; no separate completed production quantization run established. |
| [v9.2](ver9.2.md) | BF16 fit-only standard entries | Current standard reasoning/generation behavior; reasoning_bf16_fit_only launch retained. |

## V10

| ID | Change | Evidence/status |
|---|---|---|
| [v10.1](ver10.1.md) | Folded-LoRA full-width INT8+ with reasoning and generation controls | Current documented V10 family; two production run families and overhead controls retained. |

## V11

| ID | Change | Evidence/status |
|---|---|---|
| [v11.1](ver11.1.md) | Early MLP-only ratio search | Historical experiment; partial logs survive. |
| [v11.2](ver11.2.md) | Two coupled MLP branches with global half INT4 | Historical experiment. |
| [v11.3](ver11.3.md) | Global INT4 ratio sweep and additional model families | Historical experiment family. |
| [v11.4](ver11.4.md) | Final-only reasoning evaluation and current V11 specification | Current V11; full specification copied below. |

## V12

| ID | Change | Evidence/status |
|---|---|---|
| [v12.1](ver12.1.md) | One-shot component mixed precision | Historical experiment; original label: initial one-shot. |
| [v12.2](ver12.2.md) | Progressive layerwise component conversion | Historical experiment; original label: progressive_layerwise. |
| [v12.3](ver12.3.md) | Operation-level score tracking | Historical experiment; original label: progressive_operation_scores_v2. |
| [v12.4](ver12.4.md) | Whole-model precision stages with a storage cap | Historical experiment; original label: precision_stages_v3. |
| [v12.5](ver12.5.md) | Local equal-quarter prototype | Superseded attempted implementation; independent retained run not verified. |
| [v12.6](ver12.6.md) | Global equal quarters | Historical experiment; original label: v12-v4 / global_quarters_v4. |
| [v12.7](ver12.7.md) | Global equal thirds without INT2 | Current V12; original label: v12-v5_global_thirds. Full specification copied below. |

## V13

| ID | Change | Evidence/status |
|---|---|---|
| [v13.1](ver13.1.md) | GISP likelihood evaluation and accelerated MLP methods | Historical production experiment family. |
| [v13.2](ver13.2.md) | Attention KV-group pruning with ratio MLP compression | Implemented optional production extension; full experiment completion not inferred. |
| [v13.3](ver13.3.md) | Group-dot INT4 kernels and fused branch addition | Current V13 specification; measured attention/latency pilot plus optional production backends. |

## V14

| ID | Change | Evidence/status |
|---|---|---|
| [v14.1](ver14.1.md) | Attention-first structural whole-model compression | Historical initial structural experiment. |
| [v14.2](ver14.2.md) | Joint progressive structural Attention and MLP | Historical experiment; algorithm: joint_progressive_block_reconstruction_v2. |
| [v14.3](ver14.3.md) | Full-width BF16/INT4 projections | Historical alternative; algorithm: full_width_mixed_w4a16_v1. |
| [v14.4](ver14.4.md) | Hybrid QK/VO pruning and MLP INT4 | Historical experiment; algorithm: hybrid_qkvo_prune_mlp_w4_v1. |
| [v14.5](ver14.5.md) | Hybrid with explicit layer-dimension reporting | Historical output-protocol revision; compression algorithm unchanged from v14.4. |
| [v14.6](ver14.6.md) | Native GISP OpenBookQA calibration and evaluation audit | Historical dedicated dataset-correction experiment. |
| [v14.7](ver14.7.md) | Protected DEU projection and common teacher KL | Implemented and tested policy; pretrained completion not inferred. Algorithm: hybrid_deu_projection_action_kl_v2. |
| [v14.8](ver14.8.md) | All-eight-task GISP data and scoring alignment | Implemented and audited input/evaluation revision; compression policy remains v2. |
| [v14.9](ver14.9.md) | Scores-only four-ratio parallel campaign | Historical launched execution-protocol revision; compression algorithm remains v2. |
| [v14.10](ver14.10.md) | Direct output-error MLP proposals and teacher-KL decisions | Current V14; implemented/tested, no new pretrained experiment launched by this change. Full specification copied below. |

## V15

| ID | Change | Evidence/status |
|---|---|---|
| [v15](ver15.md) | MLP-only BF16/INT2 channel allocation with teacher-KL selection | Implemented and small-model tested; pretrained Qwen3-4B campaign underway. |
| [v15.3](ver15.3.md) | Add per-layer mean normalization to task/DEU neuron scores before existing global ranking | Implemented; four focused checks passed; GPU0 tmux campaign launched, results pending. |
| [v15.4](ver15.4.md) | Target-conditioned soft lower/upper MLP quantization bounds with a fixed whole-model byte budget | Implemented; five focused checks and real ARC-C four-target allocation checks passed; GPU0 tmux campaign launched as `v15_4_softbounds_1bit_qwen3_4b_gpu0_20261221_004913`, results pending. |
| [v15.5](ver15.5.md) | Uniform layer counts with fresh current-model importance every round; no soft bounds | Implemented; six CPU/CUDA functional checks passed, including initial V15.1 score agreement, changed quantized-model gradients and checkpoint recovery. No pretrained campaign launched. |

## V16

| ID | Change | Evidence/status |
|---|---|---|
| [v16](ver16.md) | Extend the V15.5 three-term importance signal to Attention QK/VO, sharing existing model passes | Implemented; seven focused CPU/CUDA tests and all four real Qwen3-4B 32-round byte schedules passed. Original Down/O DEU bases, analytic first-order QK proxy, GQA coordinates and uniform common-progress allocation. Pretrained scores belong in the live GPU1 report. The affine prototype is separate. |
| [v16.1](ver16.1.md) | Adapt layer and MLP/QK/VO allocations using joint costs from actual binary packing | Implemented; seven CPU/GPU checks passed, plus all four 32-round full-geometry storage simulations with synthetic costs. Down/O regrouping, paired QK/VO perturbations, exact whole-model byte constraints and shared-pass refresh; no fixed family quotas or per-layer bounds. Pretrained progress belongs in the live GPU0 report. |
| [v16.2](ver16.2.md) | V16 ablation retaining Output Squared Error and DEU-Weighted Error only for MLP/QK/VO | Implemented; 10 V16.2/V16 CPU checks and one V16.2 CUDA packed-execution/reload check passed. Direct V16 baseline with uniform common-progress allocation and unchanged shared current-student DEU relevance. Separate entry, artifacts and checkpoint identity; no production campaign launched. |

## V17

| ID | Change | Evidence/status |
|---|---|---|
| [v17](ver17.md) | Initialize eligible decoder weights in INT4, then progressively select INT1 structures at a target average precision using V16.2's two-term score | Implemented; seven CPU/CUDA checks and both 32-round Qwen3-4B nominal 3/2-bit geometry schedules passed. Real INT4/INT1 packed execution, shared current-state gradients, exact bytes, precision audits and strict round recovery/reload. Effective model bits are reported separately; pretrained progress belongs in the live GPU1 report. |

# STRIPv16.1: Adaptive Allocation from Joint Binary-Quantization Costs

## 1. Status and scope

**Status: implemented; seven focused CPU/GPU tests passed.** A separate storage-only simulation passed all four Qwen3-4B 32-round schedules using synthetic package costs. These checks do not establish pretrained accuracy or wall-clock performance; live experiment progress belongs in the run report. This document defines the method independently.

Use `Qwen/Qwen3-4B` with symmetric 1bit weights in selected MLP and Attention structures. Preserve the current-model importance refresh, original-reference DEU bases, three-term perturbation score, 32 compression rounds and deployed representation. Replace uniform allocation with a discrete allocation based on the cost of actual proposed quantization packages.

Allocation can vary across layers and across MLP, QK and VO. There is no fixed Attention/MLP budget split, common selected fraction, or default per-layer lower/upper bound. The global constraint is whole-model storage saving, including packing overhead. Selected-weight fraction is reported separately.

The central rule is: **construct a proposed packed state, estimate its joint module-output perturbation, and apply the existing importance formula to that perturbation.** Summed individual-neuron scores are only a candidate-generation heuristic, not the allocation objective.

## 2. Backbone, candidate identities and protected state

The default model has 36 layers, hidden width 2560, MLP width 9728, 32 query heads, 8 KV heads and head dimension 128. Query projection width is 4096; key/value projection width is 1024. Four query heads share each KV head.

| Family | One selectable structure | Available per layer |
| --- | --- | --- |
| MLP | Gate row j, Up row j and Down column j | 9728 |
| QK | One K row and its four corresponding Q rows | 1024 |
| VO | One V row and its four corresponding O columns | 1024 |

Use original-coordinate identities:

$$
e=128g+r,\qquad \mathcal H(g)=\{4g,4g+1,4g+2,4g+3\},\qquad \mathcal J(g,r)=\{128h+r:h\in\mathcal H(g)\}.
$$

Here j is an MLP intermediate-neuron index; g is a KV-group index from 0 to 7; r is a head-coordinate index from 0 to 127; e is the encoded KV coordinate; h is a query-head index; H(g) contains the four corresponding query heads; and J(g,r) gives their Q rows and O columns. QK selects K row e plus Q rows J(g,r); VO selects V row e plus O columns J(g,r). Count shared K/V weights once.

Keep activation precision, residual widths, head counts, coordinate order, native q/k normalization, RoPE, attention scaling and masks unchanged. Unselected eligible weights, embeddings, LM head and normalization parameters remain BF16. Preserve native FP32 runtime buffers such as RoPE frequencies. This method neither deletes heads nor changes KV-cache precision or trains parameters.

## 3. Binary format and candidate-specific repacking

Selected weights use one sign bit and one FP32 scale per input-axis group of 64 within each output row. Zero-pad the final group and calculate its mean absolute value over all 64 entries:

$$
\alpha_G=\frac{1}{64}\sum_{i=1}^{64}|\widetilde w_{G,i}|,\qquad b_{G,i}=\mathbf 1[\widetilde w_{G,i}\ge0],\qquad \widehat w_{G,i}=\alpha_G(2b_{G,i}-1).
$$

G denotes a packed group; i is a position within that group; the tilde denotes original BF16 master weights extended by padding; alpha is the FP32 scale; b is the sign code; and the hat denotes reconstructed weights before execution casting. Zero uses the positive code; all-zero groups reconstruct zero. Eight signs occupy one byte. A complete group occupies eight code bytes plus four scale bytes, or 1.5 effective bits per weight before other overhead. There is no additive bias or scale training.

Build each proposed branch from the original BF16 master using its **complete proposed mask in sorted original-coordinate order**. Do not quantize previously reconstructed weights again. Masters and analysis caches are excluded from deployment size.

Gate/Up/Q/K/V gather output rows, whose input grouping is stable. Down/O gather input columns: adding columns can move already-selected columns between groups and change their reconstruction. Repack the entire selected Down/O branch for every evaluated option, including changes to existing selected weights.

For an affected projection:

$$
\Delta W=W^{\mathrm{prop}}_{\mathrm{eff}}-W^{\mathrm{cur}}_{\mathrm{eff}}.
$$

W_eff is the full-coordinate effective projection represented by the mixed BF16/binary wrapper; cur is the committed current model; prop is the candidate's actual proposed packing; and Delta W is their difference. Both sides use the same reconstruction/execution-cast convention. The reference is the current state, not the original model. Stream layers/chunks rather than retaining a full-model dense reconstruction.

## 4. Calibration, margin and shared passes

Build one task-conditioned model per task and requested target, starting from fresh original weights. Tasks are ARC-C, ARC-E, BoolQ, HellaSwag, OBQA, PIQA, SIQA and Winogrande. Use up to 64,000 training-side input tokens per task, counting all option sequences, seed 0 and maximum sequence length 512. Preserve established zero-shot context/continuation encoding and retain answers when truncating context. BoolQ inputs include the passage.

Keep complete questions together. Three of every four calibration questions enter fit; the remainder form the selection pool, with the existing final-complete-question fallback and 64-option selection cap. Unused selection questions do not enter fit. Evaluation examples never determine masks or hyperparameters.

At each round, use the current student's full-continuation margin:

$$
v_t(c\mid x)=\sum_{p\in\mathcal T^{\mathrm{ans}}_{x,c}}\log P_{Q^{(t-1)}}(s_{x,c,p}\mid s_{x,c,<p}),\qquad \mathcal M_t(x)=v_t(c^*(x)\mid x)-\log\sum_{c\ne c^*(x)}\exp v_t(c\mid x).
$$

t is a round from 1 to 32; Q^(t-1) is the committed current model; x is a fit question; c is an option; c* is the gold option; s is a token, with <p denoting its prefix; T_ans contains supervised answer-token positions; P is token probability; v is complete-option continuation loglikelihood without length normalization; and M is the margin.

The existing first no-grad pass computes current likelihoods and coefficients: +1 for the gold option and negative softmax over alternatives. The existing second forward/backward pass captures both MLP and Attention statistics. Parameters remain frozen; packed operators supply activation-input gradients without training signs or scales.

Use one deterministic answer-prediction position per fit option, shared across layers and modules:

$$
p_n=\mathcal P_n[(2654435761n+104729)\bmod|\mathcal P_n|].
$$

n is the stable fit-option ordinal; P_n is its ordered eligible prediction-position list under the existing encoding convention; p_n is the selected position; vertical bars give list length; and mod is integer remainder. Do not switch to all-position scoring.

Capture current MLP inputs, Gate/Up outputs and pre-Down gated activations; Attention inputs, raw/normalized q/k states, positional tensors, V and pre-O activations; and both module-output gradients. Attention requires all causally visible keys for the sampled query. Capture any additional pre-Down values in this same pass, not an extra forward.

## 5. Fixed DEU bases, refreshed relevance and unchanged score

For each layer and module, compute an original-reference output-projection SVD once:

$$
D_{\ell b}\approx U_{\ell b}\Sigma_{\ell b}V_{\ell b}^{\top},\qquad D_{\ell M}=W^{\mathrm{orig}}_{\mathrm{down},\ell},\qquad D_{\ell A}=W^{\mathrm{orig}}_{O,\ell}.
$$

ell is the layer index; b is module type M for MLP or A for Attention; D is the original BF16 output projection; U and V contain left and right singular vectors; Sigma contains singular values; orig denotes the original master; and top denotes transpose. Use rank 128, at most 16 oversampling directions, two power iterations and seed 0, with FP32 analysis arithmetic.

Refresh relevance using the current model:

$$
g_{\ell b}=\frac{\partial\mathcal M_t}{\partial y_{\ell b,p_n}},\qquad a_{\ell b i}=\mathbb E_F\left[|\sigma_{\ell b i}(v_{\ell b i}^{\top}z_{\ell b})(u_{\ell b i}^{\top}g_{\ell b})|\right],\qquad \bar a_{\ell b i}=\frac{a_{\ell b i}}{\max(\sum_k a_{\ell b k},\epsilon)}.
$$

y is the module output before residual addition at the sampled position; z is its current pre-Down or pre-O activation; g is the current margin gradient at the complete module output; i and k index retained DEUs; sigma, u and v are the corresponding singular value and columns of U and V. E_F is the uniform mean over sampled fit-option positions. a is relevance; bar a is its within-module normalization; epsilon=10^-30 is a denominator floor. An all-zero relevance vector stays zero. The right singular vector v is distinct from likelihood v_t.

For one complete local proposed output perturbation, apply the existing three-term signal:

$$
\Phi_{\ell b}(\Delta y)=\mathbb E_F[\|\Delta y\|_2^2]+d\,\mathbb E_F\left[\sum_i\bar a_{\ell b i}(u_{\ell b i}^{\top}\Delta y)^2\right]+\mathbb E_F\left[\frac{(g_{\ell b}^{\top}\Delta y)^2}{\max(\|g_{\ell b}\|_2^2,\epsilon)}\right].
$$

Phi is local perturbation cost; Delta y is proposed-minus-current module output at each sampled position; d=2560 is output width; and norm subscript 2 denotes Euclidean norm. The terms are output squared error, DEU-weighted output squared error and normalized gradient-direction perturbation. Both existing extra-term coefficients remain 1. The basis is fixed, but activations, gradients and relevance refresh after every committed round. Do not add layer-mean normalization.

Form joint Delta y before squaring:

$$
\Phi_{\ell b}(\Delta y_1+\Delta y_2)\ne\Phi_{\ell b}(\Delta y_1)+\Phi_{\ell b}(\Delta y_2)\quad\text{in general}.
$$

Delta y_1 and Delta y_2 are two contributions within the same module. Cross-terms can amplify or cancel; regrouping can also change the individual contributions. Costs are nonnegative but need not increase with selected count. No additional Attention KL, entropy criterion, group bias, score-per-byte ranking or gradient objective is introduced. Bytes enter through the resource constraint.

## 6. Joint MLP package perturbation

An MLP option adds k_M remaining neurons to the existing mask and repacks Gate, Up and Down. From cached states, compute:

$$
a'=a+\Delta W_{\mathrm{gate}}x_M,\qquad u'=u+\Delta W_{\mathrm{up}}x_M,\qquad \Delta z_M=\operatorname{SiLU}(a')\odot u'-z_M,\qquad \Delta y_M=W^{\mathrm{cur}}_{\mathrm{down}}\Delta z_M+\Delta W_{\mathrm{down}}(z_M+\Delta z_M).
$$

k_M counts new MLP neurons; x_M is cached MLP input; a and u here are current Gate and Up outputs, distinct from DEU relevance/vectors; primes denote proposed local states; z_M is the cached current gated activation; and odot means elementwise multiplication. Delta W values are actual repacked effective differences; W_down_cur is the current effective Down matrix; Delta z_M is the joint intermediate change; and Delta y_M is the output change.

Retain the Down/input interaction and all regrouping changes. This is exact for the stated reconstructed local algebra up to execution rounding, not an exact whole-model loss change. The option cost is Phi_ell,M(Delta y_M).

## 7. Joint Attention option: QK and VO together

An Attention option is a pair (k_QK,k_VO), specifying newly selected QK and VO prefix lengths. Repack Q, K, V and O using both proposed masks. Do not independently allocate QK and VO by summing their scalar costs: they affect the same module output.

Reconstruct the current probability row from cached states with native scaling and causal/padding masks. Let p be the sampled query position, s a visible key position, h a query head and g its shared KV group. Current raw q/k vectors are q^0 and k^0. Compute:

$$
\Delta q^0_{hp}=\Delta W_{Q,h}x_{A,p},\qquad \Delta k^0_{gs}=\Delta W_{K,g}x_{A,s},\qquad \Delta q_{hp}=\mathcal R_pJ_N(q^0_{hp})\Delta q^0_{hp},\qquad \Delta k_{gs}=\mathcal R_sJ_N(k^0_{gs})\Delta k^0_{gs}.
$$

x_A is cached Attention input at the indicated position; Q,h and K,g select full-head projection blocks; mathcal R is the native position-specific RoPE linear map; and J_N is the analytic native q/k RMSNorm Jacobian applied to a direction. Keep full-head norm/RoPE effects even when only some raw coordinates change.

The analytic norm operation is:

$$
\rho(w)=\sqrt{\frac{w^{\top}w}{d_h}+\epsilon_N},\qquad J_N(w)v=\gamma\odot\left(\frac{v}{\rho(w)}-\frac{w(w^{\top}v)}{d_h\rho(w)^3}\right).
$$

w is a cached raw head vector; v in this equation is an arbitrary perturbation direction; d_h=128 is head dimension; epsilon_N and gamma are native norm epsilon and gain; and rho is the RMS denominator. This is cached arithmetic, not an extra autograd call.

Unadorned q/k below are current normalized, rotated vectors. Propagate through the current softmax row:

$$
\Delta L_{hps}=\frac{\Delta q_{hp}^{\top}k_{gs}+q_{hp}^{\top}\Delta k_{gs}}{\sqrt{d_h}},\qquad \Delta A_{hps}=A_{hps}\left(\Delta L_{hps}-\sum_u A_{hpu}\Delta L_{hpu}\right).
$$

A is current masked-softmax probability; L is the attention logit; u indexes visible keys like s; and Delta L/Delta A are first-order changes. Disallowed keys contribute zero. Higher-order norm/softmax effects and the Delta q–Delta k product are omitted.

Combine QK, V and actual repacked O changes:

$$
\Delta V_{gs}=\Delta W_{V,g}x_{A,s},\qquad \Delta z_{A,hp}=\sum_s[\Delta A_{hps}V^{\mathrm{cur}}_{gs}+A_{hps}\Delta V_{gs}+\Delta A_{hps}\Delta V_{gs}],\qquad \Delta y_A=W_O^{\mathrm{cur}}\Delta z_A+\Delta W_O(z_A+\Delta z_A).
$$

V_cur is the current projected value vector, distinct from the SVD factor; Delta V is its linear-projection change; z_A is the cached native pre-O concatenated vector; Delta z_A concatenates the head changes in original order; and Delta y_A is the joint Attention-output proxy. W_O_cur is current effective O; Delta W_O includes new and previously selected columns changed by repacking.

Retain the Delta A times Delta V and Delta W_O times Delta z_A mixed terms. Delta A is still first-order: this is neither exact Attention nor a complete second-order expansion. Use cached native z_A as reference rather than replacing it with reconstructed FP32 A-times-V and scoring backend rounding as compression error. A no-op must yield exactly zero perturbation by construction.

The Attention cost is Phi_ell,A(Delta y_A): one joint cost for both families, using O-based DEUs and current Attention-output gradients. QK selection remains an analytic first-order proxy even though candidate packing itself is represented faithfully.

## 8. Candidate packages and cost curves

Every round, rank remaining candidates separately within each layer/family with the existing V16 single-candidate three-term scores; stable ties use original IDs. These rankings generate nested prefixes, not layer quotas.

For MLP, propose several prefix lengths k_M. For Attention, propose a grid of pairs (k_QK,k_VO), including axis options and combinations. Every option includes committed selections. Evaluate real packing, exact bytes and joint cost for each option; QK and VO counts can differ.

Include no-op and packing-boundary sizes. Adding 64 MLP neurons adds 64 selected Down columns; adding 16 VO coordinates adds 64 selected O columns in this model. These are useful intervals, not mandatory package sizes. Sorted insertion can still regroup old columns. QK rows have their own byte curve. Include fine sizes near the target, expanding/refining when needed.

Record each option as:

$$
o_{\ell b}=(\mathcal S_{\ell b},B_{\ell b},C_{\ell b}),\qquad C_{\ell b}=\Phi_{\ell b}(\Delta y_{\ell b}).
$$

o denotes an option; S contains its complete mask or Attention mask pair; B is its deployed module bytes including owned metadata; and C is its current-round joint cost. No-op has cost zero and current bytes. All options are evaluated against the same committed model, not a temporarily partially updated model.

These discrete cost/storage curves, or a surface for paired Attention counts, need not be monotone or convex. Prefix restriction is an approximation and does not enumerate all masks. Candidate-grid density and refinement/resource limits are explicit fingerprinted configuration. The implemented initial grid includes zero, one/two centers and the next selected-column boundary; center is `ceil(width * final_saving / rounds / 0.85)`. MLP uses a 64-column boundary and Attention a 16-coordinate boundary for the default geometry. At most one refinement expands to quarter-center increments through four centers, plus a single new structure and the boundary. Clip sizes to remaining candidates and deduplicate; fail explicitly if the refined grid is still infeasible. These are candidate-search limits, not per-layer compression bounds.

## 9. Exact global storage and adaptive allocation

For a binary submatrix:

$$
B_{\mathrm{bin}}(n_o,n_i)=12n_o\left\lceil\frac{n_i}{64}\right\rceil.
$$

n_o/n_i are output/input widths; B_bin is sign-plus-scale bytes; and ceiling rounds up. Local totals also include BF16 complements and all gather/scatter, semantic-membership and complementary-index buffers. Use INT32 indices where supported. Count actual wrapper behavior at zero/full selection and packing boundaries, not an approximate selected-weight formula.

Preserve the 32-round target schedule and serialization reserve:

$$
r_t=r_{\mathrm{final}}\frac{t}{32},\qquad H=\min(1048576,\lfloor0.001B_0\rfloor),\qquad B_t^{\max}=\lfloor(1-r_t)B_0\rfloor-H,\qquad B_t^{\min}=\lceil(1-r_t-\tau)B_0\rceil,\qquad \tau=0.005.
$$

r_final is requested whole-model saving, normally 0.2/0.3/0.4/0.5; r_t is scheduled saving; B_0 is original registered-tensor bytes; H is header reserve in bytes; B_t_max is the registered-byte ceiling; B_t_min prevents excessive oversaving; tau is tolerated oversaving; and floor rounds down. This target is not the fraction of weights selected.

Choose one MLP option and one paired Attention option per layer:

$$
\min_{\{o_{\ell M},o_{\ell A}\}}\sum_{\ell=0}^{35}[C_{\ell M}(o_{\ell M})+C_{\ell A}(o_{\ell A})]\quad\text{subject to}\quad B_t^{\min}\le B_{\mathrm{fixed}}+\sum_{\ell=0}^{35}[B_{\ell M}(o_{\ell M})+B_{\ell A}(o_{\ell A})]\le B_t^{\max}.
$$

B_fixed is deployed state outside the local options. Count every tensor once, deduplicate tied storage and include protected state. Each option must contain previously committed selections. There are no separate MLP/QK/VO quotas.

The objective sums local current-round perturbation costs, not actual measured whole-model loss. QK/VO interactions within Attention are included. Interactions between separate modules/layers are not modeled explicitly; current-state refresh mitigates stale references without proving global accuracy preservation.

A practical solver can use discrete Lagrange search over C+lambda_B times B, followed by constrained option swaps or reduced dynamic programming near the budget. lambda_B is a nonnegative storage multiplier with cost-per-byte units, distinct from score coefficients. This optimizes the original cost under a storage constraint; it is not an individual-score-per-byte ranking. Dual search can miss unsupported discrete options and need not find a global optimum.

Keep a complete option archive for repair. Pareto frontiers can accelerate upper-budget search, but an otherwise dominated option may be needed inside the two-sided byte band. Do not permanently discard options by ordinary cost/byte dominance when this removes feasible band solutions. Equal-byte higher-cost options can be removed for the current-round objective.

If no offered solution is feasible, refine prefix lengths and paired Attention combinations using cached arithmetic. Repair uses exact packing and joint costs, never estimated bytes or stale scalar-score sums. Tentative new selections can change; committed selections cannot be undone. If declared refinement limits are exhausted or no legal nested solution is found, stop explicitly with diagnostics. Do not relax targets, silently restore uniform quotas, or report infeasible allocations as complete.

## 10. Round procedure and model-pass contract

1. Load the committed current student; verify source, calibration and membership fingerprints.
2. Run existing likelihood and shared forward/backward passes; refresh margin coefficients, gradients and relevance.
3. Rank remaining candidates and construct local prefix options.
4. Repack from original BF16 masters. Compute exact bytes and joint MLP/paired-Attention costs with cached states.
5. Solve the global budget problem; refine and repair using the same caches.
6. Materialize the selected model once. Verify masks, native geometry, protected tensors, exact bytes and agreement with option tables before committing all layers.
7. Run the existing original-teacher choice-KL diagnostic on its unchanged schedule. It is neither an allocation term nor an acceptance gate.
8. Atomically save the round. Use this actual packed model as the next round's reference.

Whole-model calibration forward/backward counts must match V16 on identical records. Candidate repacking, analytic norm/softmax derivatives, local matrix arithmetic, solver refinement and transfers add computation but must not invoke the model, Attention module or autograd again. Existing teacher extraction, diagnostics and evaluation keep their original schedule. Production has no additional candidate-validation forward.

Chunk candidates/options and stream layers; reuse current probability rows. Report peak memory, extra cache size, candidate/refinement counts, packing time, scoring time and allocation time. Equal model-pass counts do not imply equal wall-clock time.

## 11. Checkpoints, reporting and evaluation

Use a distinct algorithm identity, provisionally `stripv16_1_joint_package_allocation_v1`. Keep the symmetric-binary tensor format while storing allocation state separately. Save memberships, original-coordinate mappings, packed codes/scales, config/runtime buffers, round number, SVD identity, calibration/sampling hashes, candidate-grid and solver configuration, selected cost components and source fingerprints. Resume only from a fully committed compatible state; restore or rebuild caches against it.

Record each round/layer's cumulative and new MLP/QK/VO counts, selected-weight fraction, local bytes, assigned saving, all three cost terms, paired Attention option, old-column regrouping changes, model-pass counters, refinement counts and solver status. Save cost/storage curves or reproducible summaries. Label approximate optimization honestly.

Before evaluation, verify protected digests, registered bytes, checkpoint reload outputs and existing diagnostics. Separately measure the serialized deployment artifact, excluding calibration masters, caches and analysis logs; require serialized saving within the requested target interval. Header reserve does not replace the actual serialized-size check.

Use established official splits, zero-shot continuation likelihood and encoding, with no chat template or generated chain of thought. Preserve accuracy and accuracy normalized. Separate target-task results from cross-task transfer; each task/target starts fresh. Reports/tables/figures are English; requested GPU runs use tmux. When allocation figures are requested, use ARC-C final-count MLP/QK/VO panels with no lower initial-allocation panel.

Compare V16/V16.1 at matched actual whole-model savings, calibration records, prompts, metrics and seed. Report allocation and runtime with accuracy. Adaptive allocation is a hypothesis for improving quality, not an established result.

## 12. Required checks before experiments

- Verify production forward/backward counts equal V16; capture hooks must not change outputs or gradients.
- Verify no-op perturbation is exactly zero and its bytes match the current model.
- Verify Down/O column insertion changes old reconstructions when appropriate and these changes enter package costs.
- Compare joint MLP and fixed-probability VO algebra with explicit small local calculations, including interaction terms and rounding tolerances. Test-only forwards are outside production.
- Verify joint QK/VO scores include cross-terms and can differ from individual-score sums.
- Check analytic norm/RoPE/softmax derivatives with finite differences; separately assess finite 1bit QK proxy error, since derivative correctness does not guarantee finite-change rankings.
- Check shared GQA coordinates, original order, paired Attention grids and unchanged native dimensions.
- Verify exact bytes at zero/full selection and 63/64/65 selected-column boundaries against actual wrappers and serialization.
- Compare allocation with exhaustive tiny option sets, including nonconvex costs, nonmonotone bytes and solutions outside a simple Pareto frontier.
- Verify nesting, two-sided budgets, explicit failure and interrupted-round recovery. Failed tentative solves leave the committed model unchanged.
- Verify source/checkpoint compatibility and reject affine-binary or incompatible allocation identities.

## 13. Implementation ownership

Follow the repository layout: `methods/stripv16_1/` implements package costs, byte tables, allocation and orchestration; `run_stripv16_1.py` is the public entry; `cmd/stripv16_1_reasoning/run_1bit.sh` sets GPU0 launch configuration; and `tests/test_stripv16_1.py` supplies focused checks. Reuse compatible V16 capture/packing interfaces with explicit fingerprints.

Artifacts use `stripv16_1_1bit` under existing outputs/logs/NPZ roots; live English reports belong in `docs/reports/`. Validation records are in `logs/verification/stripv16_1/`. Existing V16 method sources remain separate. Experiments are launched in tmux when requested.

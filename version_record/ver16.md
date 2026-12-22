# STRIPv16: Extend V15.5 Importance to Attention Without Extra Model Passes

## 1. Status and version identity

V16 is implemented and seven focused CPU/CUDA tests passed, including shared-pass identity, analytic Attention scores, native GQA, exact storage and checkpoint recovery. All four Qwen3-4B target schedules are byte-feasible across 32 rounds. No completed pretrained Attention accuracy or speedup result is claimed; execution progress belongs in the live experiment report. V16 denotes the V15.5 extension to Attention requested by the user. The earlier scale-plus-offset prototype is retained separately under `methods/affine_binary/` and `run_affine_binary.py`; its historical tests do not validate this Attention method.

The default backbone is `Qwen/Qwen3-4B`. Preserve V15.5 calibration, task objective, sampled positions, original-reference DEU bases, three-term importance formula, uniform allocation across layers, 32-round schedule and nested quantization masks. Add Attention QK and VO candidates using the same importance signals. Reuse the existing whole-model likelihood and backward passes; do not add an Attention-specific loss pass, backward pass, or per-candidate model forward.

Use the existing symmetric binary format: one sign bit per selected weight and one FP32 scale per group of 64 input weights. Do not silently add the archived prototype's group bias, introduce INT2 as the default, replace importance with score-per-byte, or switch to GISP-style nonuniform layer allocation. This is weight compression with preserved dimensions, not head deletion or KV-cache quantization.

## 2. Native Qwen3 geometry and protected state

The backbone has 36 decoder layers, hidden width 2560, MLP width 9728, 32 query heads, 8 KV heads and head dimension 128. Four query heads share each K/V head. The Q projection output width is 4096, which is different from the hidden width.

| Projection | Original weight shape | Selected part |
| --- | --- | --- |
| Gate / Up | 9728 x 2560 | Coupled intermediate-neuron rows |
| Down | 2560 x 9728 | Matching intermediate-neuron columns |
| Q | 4096 x 2560 | Query-head coordinate rows |
| K / V | 1024 x 2560 | Shared KV-head coordinate rows |
| O | 2560 x 4096 | Matching query-head coordinate columns |

Keep all residual dimensions, head counts, q/k norms, RoPE, causal masks, Attention scaling and activations unchanged. Embeddings, LM head and normalization weights remain BF16; retain native FP32 runtime buffers such as RoPE frequencies. Reassemble linear outputs in original head/coordinate order before native reshape, normalization and attention. Never renumber a surviving head or confuse hidden width with Q width.

## 3. Binary storage and original master weights

Partition each output row along its input axis into groups of 64. Zero-pad the final group exactly as in V15.5. Its scale is the FP32 mean absolute padded-group weight; one-bit codes reconstruct negative or positive scale. Zero uses the positive code; all-zero groups reconstruct zero. Pack eight codes per byte. There is no additive group bias and no training of weights, codes or scales.

Build each changed branch from the original BF16 master weights, not from previously dequantized values. Masters are calibration-side data and are excluded from deployed storage. Final selected-column Down and O grouping can change when masks grow; rebuild those branches and record the actual packed bytes. A full binary group costs 8 code bytes plus 4 scale bytes: 1.5 effective bits per weight before padding and indices.

## 4. Calibration and task objective

Use independent task-conditioned calibration for ARC-C, ARC-E, BoolQ, HellaSwag, OBQA, PIQA, SIQA and Winogrande. For each task, use up to 64,000 training-side input tokens, counting all option sequences, seed 0 and maximum sequence length 512. Construct zero-shot context/continuation requests from the established evaluation tasks, preserve answers when truncating context, and normalize token boundaries with the existing encoding routine. Evaluation examples never determine scores or memberships.

Keep complete questions together. Three of every four calibration questions enter fit; the remaining questions enter the selection pool. Use the final complete question as fallback when necessary. Retain complete selection questions within the existing 64-option cap. Unused selection-pool questions do not enter fit. Preserve V15.5's one deterministic answer-prediction position per fit option, shared across every layer and both module types. Do not switch to all-position scoring or the eight-position protocol.

For round t, compute complete-option likelihoods on the actual current student and form the same gold margin:

$$
v_t(c\mid x)=\sum_{p\in\mathcal T_{x,c}^{\mathrm{ans}}}\log P_{Q^{(t-1)}}(s_{x,c,p}\mid s_{x,c,<p}),\qquad \mathcal M_t(x)=v_t(c^*(x)\mid x)-\log\sum_{c\ne c^*(x)}\exp v_t(c\mid x).
$$

- $t$: Compression round, starting at 1; $Q^{(t-1)}$: Current packed student before the round.
- $x$: Complete fit question; $c$: Answer-option index; $c^*(x)$: Gold option.
- $s_{x,c,p}$ and $s_{x,c,<p}$: Token at position p and its preceding tokens.
- $\mathcal T_{x,c}^{\mathrm{ans}}$: Supervised answer-token positions; $P_Q$: Student token distribution.
- $v_t$: Full continuation loglikelihood, without length normalization; $\mathcal M_t$: Gold-versus-alternatives margin.

Recompute the gold coefficient +1 and alternative coefficients minus softmax of their current likelihoods, exactly as in V15.5. The first existing no-grad pass computes these coefficients. The existing second forward/backward pass captures both MLP and Attention statistics. Parameters remain frozen; only activation derivatives are needed.

## 5. Shared DEU construction for MLP and Attention

Represent each module as an intermediate activation followed by an output projection:

$$
y_{\ell,b}=D_{\ell,b}z_{\ell,b},\qquad D_{\ell,\mathrm{MLP}}=W_{\mathrm{down},\ell},\qquad D_{\ell,\mathrm{Attn}}=W_{O,\ell}.
$$

- $\ell$: Zero-based decoder-layer index; $b$: Module type, MLP or Attention.
- $z_{\ell,\mathrm{MLP}}$: SiLU(Gate output) multiplied elementwise by Up output, width 9728.
- $z_{\ell,\mathrm{Attn}}$: Concatenated attention-head outputs immediately before O, width 4096.
- $D_{\ell,b}$: Original BF16 output matrix; $y_{\ell,b}$: Module output before its residual addition, width 2560.

For each original Down and O matrix, compute fixed rank-128 FP32 randomized SVD factors, with at most 16 oversampling directions, two power iterations and seed 0. These extra decompositions are offline weight operations, not additional model forwards. Refresh relevance using current activations and the same backward gradients:

$$
D_{\ell,b}\approx U_{\ell,b}\Sigma_{\ell,b}V_{\ell,b}^{\top},\qquad g_{\ell,b}(x,c)=\frac{\partial\mathcal M_t(x)}{\partial y_{\ell,b,p(x,c)}},\qquad a_{\ell,b,i}=\mathbb E_F\left[\left|\sigma_{\ell,b,i}(v_{\ell,b,i}^{\top}z_{\ell,b})(u_{\ell,b,i}^{\top}g_{\ell,b})\right|\right],\qquad \bar a_i=\frac{a_i}{\max(\sum_k a_k,\epsilon)}.
$$

- $U,\Sigma,V$: Fixed original-reference SVD matrices, with layer/module subscripts shown in the equation.
- $i,k$: Retained DEU indices; $\sigma_i$: Singular value; $u_i,v_i$: Corresponding columns of U and V.
- $p(x,c)$: Fixed V15.5 sampled prediction position for option c of question x.
- $g$: Current task-margin gradient at the module's summed output, not the gradient of an isolated precision branch.
- $\mathbb E_F$: Uniform mean over the sampled fit-option positions, as in V15.5.
- $a_i,\bar a_i$: Current relevance and its within-module unit-sum normalization.
- $\epsilon=10^{-30}$: Numerical denominator floor. An all-zero relevance vector stays zero.

MLP uses Down's basis and Attention uses O's basis. Do not reuse the Down basis for Attention or add a different Attention-specific importance objective. Both module types use current packed activations and gradients; neither uses stale original-teacher gradients after compression changes the student.

## 6. GQA-compatible candidate identities

Use coordinate-level groups to retain the neuron-level granularity of V15.5. There are 9728 MLP candidates and 1024 candidates in each Attention family per layer.

$$
e=128g+r,\qquad \mathcal H(g)=\{4g,4g+1,4g+2,4g+3\},\qquad \mathcal J(g,r)=\{128h+r:h\in\mathcal H(g)\}.
$$

- $g$: KV-group index, from 0 to 7; $r$: Head-coordinate index, from 0 to 127.
- $e$: Encoded shared-coordinate candidate ID, from 0 to 1023.
- $h$: Query-head index; $\mathcal H(g)$: Four query heads sharing KV group g.
- $\mathcal J(g,r)$: Their four matching Q output rows / O input columns.

Candidate actions are:

| Family | One candidate changes | Unchanged by that action |
| --- | --- | --- |
| MLP neuron j | Gate row j, Up row j, Down column j | Attention |
| QK coordinate e | Q rows in J(g,r), K row e | V and O weights |
| VO coordinate e | V row e, O columns in J(g,r) | Q and K weights |

All weights belonging to one candidate change precision together. A shared K or V coordinate is counted once even though four query heads use it. QK and VO memberships are separate. Quantization retains all coordinates, so individual RoPE coordinates are never deleted or renumbered; the native transform still acts on full head vectors.

## 7. Capture Attention statistics in existing passes

Extend hooks in the existing margin forward/backward pass to collect the current Attention input to Q/K/V, raw q/k norm inputs, post-norm/post-RoPE Q/K, V, pre-O head activations and Attention-output gradient. MLP captures remain unchanged. Remove hooks in a finally block.

Only the chosen query position needs an Attention-output score, but its K/V dependency spans all causally visible keys. Therefore cache the necessary key-side input/K/V values for that sequence. Storing those key positions does not change the sampled score population. Move detached features to CPU or stream one layer at a time rather than retaining every layer's full tensors on GPU.

Native SDPA may not expose probabilities. Reconstruct the current probability row from cached current Q/K once per required query head/position, using the original scale and exact causal/padding mask. This is shared cache arithmetic, not a candidate Attention forward. Do not materialize all query-by-key probabilities or turn on output_attentions in a way that replaces the actual deployment backend.

Use q_norm/k_norm hooks for raw and normalized vectors. If post-RoPE tensors are not exposed by native attention, reconstruct them from those cached normalized vectors and the position-specific cosine/sine tensors already supplied to the current forward. Do not execute the Q/K projections or normalization modules a second time merely to capture features.

## 8. Weight-perturbation proxy without candidate forwards

For every still-BF16 candidate, obtain its proposed binary weights using the same reference grouping as V15.5: Gate/Up/Q/K/V row grouping and full original-order Down/O column grouping. Compute proposed-minus-current weight differences from original BF16 values. Existing selected weights remain in their actual current state.

For a QK action, propagate its linear-projection perturbation through cached q/k norm states and RoPE analytically:

$$
\Delta q^0_p=\Delta W_Q x_p,\qquad \Delta k^0_s=\Delta W_K x_s,\qquad \Delta q_p\approx R_pJ_N(q^0_p)\Delta q^0_p,\qquad \Delta k_s\approx R_sJ_N(k^0_s)\Delta k^0_s.
$$

- $p$: Sampled query position; $s$: A causally visible key position.
- $x_p,x_s$: Cached current Attention projection inputs at those positions.
- $W_Q,W_K$ and their $\Delta$ values: Current projections and candidate weight changes in affected head coordinates.
- $q^0,k^0$: Cached inputs to native q/k RMSNorm, per full head vector.
- $q,k$: Current normalized and rotated query/key vectors; $R_p,R_s$: Original position-specific RoPE linear maps.
- $J_N$: Analytic RMSNorm Jacobian applied to a vector; this is algebra, not an autograd JVP/VJP call.

Use the actual q/k norm gain and epsilon. For one head vector:

$$
\rho(w)=\sqrt{\frac{w^{\top}w}{d_h}+\epsilon_N},\qquad J_N(w)v=\gamma\odot\left(\frac{v}{\rho(w)}-\frac{w(w^{\top}v)}{d_h\rho(w)^3}\right).
$$

- $w$: Cached raw head vector; $v$: Its perturbation; $d_h=128$: Head dimension.
- $\gamma$: Original q_norm or k_norm gain vector; $\epsilon_N$: Native RMSNorm epsilon.
- $\rho(w)$: RMS denominator; $\odot$: Elementwise multiplication.

Then apply the softmax Jacobian analytically at the current probability row:

$$
\Delta L_{hps}=\frac{\Delta q_{hp}^{\top}k_{gs}+q_{hp}^{\top}\Delta k_{gs}}{\sqrt{d_h}},\qquad \Delta A_{hps}\approx A_{hps}\left(\Delta L_{hps}-\sum_u A_{hpu}\Delta L_{hpu}\right),\qquad \Delta z_{hp}\approx\sum_s\Delta A_{hps}v_{gs}.
$$

- $L$: Scaled QK attention logits; $A$: Current masked-softmax probabilities.
- $h$: One of the four affected query heads; $g$: Its shared KV group.
- $s,u$: Causally visible key positions; $v_{gs}$: Current V vector, distinct from an SVD right vector by its head/position subscripts.
- $\Delta L,\Delta A,\Delta z$: Candidate logit, probability and head-output perturbations.

The mask is fixed and disallowed keys contribute zero. Include effects on all head dimensions induced by q/k norm and RoPE, even when the candidate changes only one raw coordinate. Do not assume norm or softmax is linear. Ignore second-order QK products and higher-order norm/softmax terms, and label the result as a first-order QK proxy.

For VO, current probabilities are unchanged. Propagate V changes and the O-column changes using cached activations:

$$
\Delta v_{gs}=\Delta W_Vx_s,\qquad \Delta z_{hp}=\sum_s A_{hps}\Delta v_{gs},\qquad \Delta y_p^{VO}=W_O^{\mathrm{cur}}\Delta z_p+\Delta W_O^{\mathrm{proxy}}(z_p+\Delta z_p),\qquad \Delta y_p^{QK}\approx W_O^{\mathrm{cur}}\Delta z_p.
$$

- $\Delta W_V$: Candidate V-row change; $\Delta v$: Resulting V-vector change.
- $z_p,\Delta z_p$: Full pre-O concatenated head vector and its perturbation, with zeros outside affected heads/coordinates where appropriate.
- $W_O^{\mathrm{cur}}$: Actual current effective O projection, including existing binary columns.
- $\Delta W_O^{\mathrm{proxy}}$: Candidate O-column perturbation under reference grouping.
- $\Delta y^{VO},\Delta y^{QK}$: Attention-output perturbation proxies used in the common score.

The VO expression retains the bilinear O/V interaction. It is exact for the stated fixed grouping proxy and cached probabilities, up to execution rounding; final selected-column regrouping can still differ. QK remains an approximation. Compute in chunks with FP32 score accumulation; do not construct a dense Jacobian. No candidate-specific model forward, Attention-module forward, backward or autograd.grad call is required. Local matrix arithmetic and probability-row reconstruction still have a computational cost.

## 9. Exactly the V15.5 three-term importance signal

For both MLP and Attention candidates, use the same formula:

$$
S_c=\mathbb E_F[\|\Delta y_c\|_2^2]+d\,\mathbb E_F\left[\sum_i\bar a_i(u_i^{\top}\Delta y_c)^2\right]+\mathbb E_F\left[\frac{(g^{\top}\Delta y_c)^2}{\max(\|g\|_2^2,\epsilon)}\right].
$$

- $c$: Candidate within one layer and family; use that module's relevance, SVD output vectors and output gradient.
- $\Delta y_c$: Candidate output perturbation at the fixed sampled position; MLP retains the existing V15.5 perturbation proxy.
- $d=2560$: Module output width, shared by MLP and Attention.
- $\|\cdot\|_2$: Euclidean norm; $\top$: Transpose. Other symbols retain their definitions above.

The terms are output MSE, DEU-weighted output MSE, and gradient-direction perturbation. Existing coefficients lambda and mu both remain 1. V15.5 uses the opposite sign for its before-minus-after perturbation; all three terms are quadratic, so that convention does not change the score.

Lower scores are quantized first within the assigned family and layer. Preserve the original within-module relevance normalization and per-sample squared-gradient-norm denominator. Do not add score-per-byte division, layer-mean normalization, Attention-map KL, a separate entropy criterion or another task objective. The Attention extension changes how its perturbation is estimated, not what signals determine importance.

## 10. Uniform layer allocation and a fixed family policy

Keep the same selected count in every equal-width layer for each family. To specify the new Attention/MLP budget split without introducing another importance allocator, use one common selection-progress fraction across all three families:

$$
k_M(\theta)=\lfloor9728\theta\rfloor,\qquad k_{QK}(\theta)=\lfloor1024\theta\rfloor,\qquad k_{VO}(\theta)=\lfloor1024\theta\rfloor,\qquad 0\le\theta\le1.
$$

- $\theta$: Shared candidate-selection progress, determined by exact whole-model bytes.
- $k_M,k_{QK},k_{VO}$: Selected counts per layer for the MLP, QK and VO families.
- $\lfloor\cdot\rfloor$: Integer floor. Rounding can cause a family to remain unchanged for one scheduled step.

This fixed family-progress rule is an explicit extension of V15.5's uniform-count policy. It does not claim to be a learned optimal split. Importance chooses identities within each family; it does not redistribute counts across layers or families. With Attention disabled as a control, the policy reduces to the V15.5 MLP-only count scan. Any alternative family ratio is a separately labeled ablation chosen before evaluation.

## 11. Exact deployed storage and the 32-round schedule

For one binary submatrix, use:

$$
B_{\mathrm{bin}}(n_o,n_i)=n_o\left\lceil\frac{n_i}{64}\right\rceil(8+4),\qquad B_{\mathrm{model}}(\theta)=B_{\mathrm{fixed}}+\sum_{\ell,b}B_{\ell,b}(\theta)+B_{\mathrm{indices}}(\theta).
$$

- $n_o,n_i$: Output/input widths of a packed submatrix.
- $\lceil\cdot\rceil$: Integer ceiling; 8 and 4 are code and FP32-scale bytes per group.
- $B_{\mathrm{fixed}}$: Unchanged registered tensors, deduplicating tied storage and preserving native buffers.
- $B_{\ell,b}$: Actual BF16 complements plus packed projection tensors in module b of layer ell.
- $B_{\mathrm{indices}}$: All registered membership and gather/scatter metadata, including any stored complementary indices.
- $B_{\mathrm{model}}$: Full registered-tensor storage. Original BF16 masters and analysis caches are excluded.

Preserve original coordinate order and store candidate identities as INT32 where possible. Do not assume QK, VO and MLP candidates save the same number of bytes, despite using the same score formula. Count shared K/V once. Compute candidate-count byte tables from the actual executable wrappers, including padding, scales and every index buffer; verify table values against instantiated modules at boundary counts. Serialized checkpoint headers are checked separately.

For a final requested saving, preserve the existing linear schedule and reserve:

$$
r_t=r_{\mathrm{final}}\frac{t}{32},\qquad H=\min(1048576,\lfloor0.001B_0\rfloor),\qquad C_t=\lfloor(1-r_t)B_0\rfloor-H,\qquad \tau=0.005.
$$

- $r_{\mathrm{final}}$: Requested whole-model saving, 0.2/0.3/0.4/0.5; $r_t$: Scheduled saving after round t.
- $B_0$: Original registered-model bytes; $H$: Checkpoint-header reserve; $C_t$: Registered-byte ceiling.
- $\tau$: Maximum permitted oversaving as a fraction of original bytes.

Scan all distinct count tuples induced by the common theta breakpoints; Down/O padding can make byte costs nonmonotonic. Choose the smallest theta not below the previous round's theta that meets both the ceiling and the scheduled saving interval [r_t, r_t + tau]. Fail explicitly if no legal tuple exists; never silently relax the budget or turn uniform allocation into global layer redistribution. Add the lowest-scoring remaining candidates needed for each assigned count, with original candidate ID as the stable tie-breaker. Masks are nested.

## 12. One round and its model-pass contract

1. Load the actual committed mixed Attention/MLP student and record membership hashes.
2. Run the existing complete-option likelihood pass to refresh margin coefficients.
3. Run the existing forward/backward pass, capturing both module types at the same sampled positions.
4. Refresh Down/O DEU relevance using those shared measurements.
5. Estimate all still-BF16 candidate perturbations by cached arithmetic, then apply the unchanged three-term score.
6. Scan exact bytes for the scheduled uniform count tuple and select the lowest-scoring remaining candidates per layer/family.
7. Rebuild changed packed branches from original weights, preserving native head/coordinate order.
8. Verify registered bytes, masks and protected state; record the original-teacher choice KL using the same diagnostic calls as V15.5.
9. Atomically save the committed round, memberships, scales, scores, allocation and source fingerprints.
10. Continue to the next round using the new actual model state.

The number of whole-model calibration forwards/backwards must equal the V15.5 schedule on the same records. Hooks, extra original-weight SVDs, cache transfers, current-probability reconstruction and local score arithmetic are extra work, but do not add neural model passes. Existing teacher-target extraction, diagnostic KL and final evaluation remain; they are not removed or counted as free. Do not silently introduce an extra candidate-validation pass.

Original-teacher choice KL is a diagnostic, not a new Attention ranking term or a monotonic gate. Compression need not reduce KL. Keep the original teacher fixed. Never use official evaluation labels to select precision masks or hyperparameters.

## 13. Checkpoints, artifacts and evaluation

Save explicit format/algorithm identities for symmetric-binary MLP plus GQA-coordinate QK/VO quantization. Retain all three memberships, their original-coordinate mapping, native model config, FP32 runtime buffers, group scales, packed signs, round state and source/data hashes. Restore exact dimensions and module types before strict state loading. Reject archived affine-binary checkpoints; a stored offset must not be silently ignored.

On final save, verify exact pre/post-reload probe outputs, registered bytes, protected tensors and the diagnostic choice KL. Verify serialized storage meets the requested target tolerance before official evaluation. Resume only from a committed round with matching source and data fingerprints; do not mix scores or masks from different approximation variants.

Evaluate zero-shot on the established official test/validation splits using the existing answer-continuation likelihood tasks and no chat template. Preserve both acc and acc_norm. Report target-task results separately from cross-task transfer. Each task-conditioned model and each requested saving starts from fresh original weights. If allocation plots are requested, export ARC-C only, with no lower initial-allocation panel.

Record each round's actual bytes, common family counts, per-layer memberships, source pass counts, fit-option hashes, DEU relevance, score components, current-model gradient fingerprints and current probability-row/proxy configuration. Label QK results as first-order-proxy selection. No pretrained accuracy benefit is assumed.

## 14. Required implementation checks before an experiment

- Verify shared-pass output gradients/relevance equal separately instrumented measurements without adding those separate measurements to production runs.
- Count root model forward and backward calls to establish the same production pass budget as V15.5.
- Verify O-based relevance and all three score terms against explicit small-model calculations.
- Verify q/k RMSNorm and masked-softmax analytic directional derivatives against finite differences in a dedicated test, including shared KV groups, RoPE and causal boundaries.
- Check first-order QK approximation error over multiple perturbation magnitudes; 1bit changes can be large, so derivative correctness does not guarantee accurate finite-change rankings.
- Check the VO cached expression against an explicit fixed-proxy candidate calculation, preserving the O/V interaction term.
- Verify inactive heads/coordinates, native norms and protected tensors remain unchanged, and a selected shared K/V coordinate affects all four corresponding query heads.
- Verify mixed row/column forward, frozen input gradients, exact bytes at group boundaries, uniform counts, nested masks and strict checkpoint roundtrips.
- Treat any optional exact-candidate-forward audit as a separately labeled validation run; it is not part of the no-additional-pass production method.

## 15. Implementation ownership and execution

`methods/stripv16/` owns this Attention extension. The public entry is `run_stripv16.py`; the GPU1 launcher is `cmd/stripv16_reasoning/run_1bit.sh`. `statistics.py` captures both module types in the same passes and constructs original Down/O SVD factors. `attention.py` performs cached analytic scoring; `scoring.py` combines it with the unchanged MLP score. `lowbit.py` implements mixed row/column projections and strict format-aware reload; `allocation.py` scans exact common-progress bytes; `runtime.py` commits rounds and supports interrupted-target recovery. `tests/test_stripv16.py` verifies the method independently of the archived affine prototype.

Experiment artifacts use `stripv16_1bit` under the established outputs/logs/npz roots; live English reports belong in `docs/reports/`. Start GPU campaigns in tmux when requested. The archived affine prototype remains independently callable under its descriptive name and must never be reported as this Attention version.

The cached scorer uses O-group Gram matrices and O-to-DEU projections to contract the same output-error formula without materializing every candidate's full hidden output. VO uses a small basis of current/proposed O columns and retains its bilinear interaction. These are algebraic evaluation changes, not new score signals. Cached features are detached to CPU and scored in length-sorted batches with a default maximum of eight options and 2048 key tokens per local batch. Batch sizing changes arithmetic scheduling, not calibration examples or candidate definitions.

Before production launch, run the focused checks with `RUN_V16_CUDA_TEST=1 CUDA_VISIBLE_DEVICES=1 python -m unittest tests.test_stripv16 -v`. Verification records and all four real-geometry byte schedules are under `logs/verification/stripv16/`. Production defaults are Qwen3-4B, eight task-conditioned calibrations, four requested saving targets, 32 shared-importance rounds, seed 0 and rank 128. Existing teacher-target, KL-diagnostic and final MLP-fit-input calls are retained; the measured round capture adds zero Attention model passes.

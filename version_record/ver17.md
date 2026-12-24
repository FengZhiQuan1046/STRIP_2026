# STRIPv17: INT4 Initialization with Progressive INT1 Selection at a Target Average Precision

## 1. Status and objective

**Status: implemented; seven focused CPU/CUDA checks passed on GPU1.** Both complete Qwen3-4B 32-round nominal precision schedules at 3 and 2 bits passed exact geometry/storage checks. These are functional and storage checks, not pretrained quality or speedup results. Experiment progress belongs in the live run report.

The default backbone is `Qwen/Qwen3-4B`. Initialize all eligible decoder projection weights in INT4, then progressively convert selected MLP neurons and Attention QK/VO coordinates to symmetric 1bit representation. Control the average precision through a configurable target instead of reusing the previous 0.2/0.3/0.4/0.5 BF16 storage-saving labels.

Preserve V16.2's two-term importance signal: output squared error plus hidden-width-scaled DEU-weighted output error. Keep current-model gradient/relevance refresh, original-reference SVD bases, uniform counts across equal-width layers, common family progress, 32 rounds, nested masks and frozen parameters. The candidate transition becomes **INT4 to INT1**. All measurements used to rank candidates must reflect that transition and the current mixed INT4/INT1 student.

The main configuration parameter is `target_avg_bits`, with a required recorded `budget_mode`. The default mode, `nominal_quantized`, controls the nominal average code precision within eligible decoder weights. A separately selected `effective_model` mode controls actual whole-model storage bits per original parameter. These quantities must never share an ambiguous label.

## 2. Quantization scope and native geometry

Eligible matrices are Gate, Up, Down, Q, K, V and O in every decoder layer. They all start INT4. No eligible weight stays BF16 after initialization. Embeddings, the tied LM head, normalization parameters and other state outside these matrices retain native precision. Count them when reporting whole-model storage. Quantizing embeddings or the LM head would be a separately configured scope extension, not the default V17 method.

For Qwen3-4B, use 36 layers, hidden width 2560, MLP width 9728, 32 query heads, 8 KV heads and head dimension 128. The Q/O head-coordinate width is 4096; the shared K/V width is 1024. Preserve native q/k norms, RoPE, attention scaling and masks, GQA sharing, SDPA, all dimensions and activation precision. No heads or coordinates are removed.

| Family | One INT4-to-INT1 action | Candidates per layer |
| --- | --- | --- |
| MLP | One Gate row, matching Up row and Down column | 9728 |
| QK | One K coordinate row and the matching four Q coordinate rows | 1024 |
| VO | One V coordinate row and the matching four O columns | 1024 |

For original-coordinate bookkeeping:

$$
e=d_hg+r,\qquad \mathcal H(g)=\{Rg,\ldots,Rg+R-1\},\qquad \mathcal J(g,r)=\{d_hh+r:h\in\mathcal H(g)\}.
$$

Here g is a KV-head index; r is a coordinate within that head; e is its encoded shared-coordinate ID; d_h=128 is head dimension; R=4 is the number of query heads sharing a KV head; h is a query-head index; H(g) contains those query heads; and J(g,r) identifies their Q rows/O columns. Shared K/V weights are counted once. QK and VO masks are distinct.

## 3. Stage A: construct the all-INT4 student

Load fresh original BF16 weights for each independent task/target run. Before replacing them, construct the fixed original Down/O SVD analysis bases and extract the same original-teacher choice targets used for diagnostics. Keep original BF16 master weights on the calibration side, outside the deployed representation.

Pack every eligible matrix with row-wise input-axis groups of 64, one FP32 scale per group and two 4bit codes per byte. Use the existing project's symmetric signed INT4 convention, with clipping factor 1:

$$
s_{4,G}=\begin{cases}\max_i|\widetilde w_{G,i}|/7,&\max_i|\widetilde w_{G,i}|>0,\\1,&\text{otherwise},\end{cases}\qquad q_{4,G,i}=\operatorname{clip}(\operatorname{round}(\widetilde w_{G,i}/s_{4,G}),-7,7),\qquad c_{4,G,i}=q_{4,G,i}+8,\qquad \widehat w_{4,G,i}=s_{4,G}q_{4,G,i}.
$$

G denotes a group; i is an entry within it; tilde w is the original BF16 weight extended with zero padding to 64 entries; s_4 is the FP32 scale; q_4 is the signed integer; c_4 is the unsigned nibble stored in the packed tensor; and hat w_4 is reconstruction before execution casting. Use the existing nearest-rounding convention. The available reconstruction integers are -7 through 7; this is the project's 15-level signed INT4 format, not CMPQ's learned-centroid quantizer. All-zero groups reconstruct zero. There is no additive offset, learned clipping, outlier side matrix or reconstruction training.

The initialized student must execute real packed INT4 weights. Dequantized matrix temporaries are permitted for reference execution or input gradients, but are not persistent deployed BF16 copies. A fused execution path must be validated independently; reduced packed storage does not establish a latency improvement.

Record the all-INT4 model as the zero-INT1 baseline. Evaluate that baseline separately using the same official evaluation protocol, without using its scores to select masks or targets. It is identical across calibration tasks when initialization settings are identical and can be reused with a matching fingerprint.

## 4. Stage B: mixed INT4/INT1 representation

For selected weights, preserve the existing symmetric binary group-64 representation:

$$
s_{1,G}=\frac{1}{64}\sum_{i=1}^{64}|\widetilde w_{G,i}|,\qquad c_{1,G,i}=\mathbf 1[\widetilde w_{G,i}\ge0],\qquad \widehat w_{1,G,i}=s_{1,G}(2c_{1,G,i}-1).
$$

s_1 is the FP32 binary scale; c_1 is the sign code; hat w_1 is binary reconstruction; and the remaining group/weight symbols are defined above. Pack eight signs per byte. Zero uses the positive sign; zero-scale groups reconstruct zero. Padding contributes to the mean exactly as in V16.2.

Build both precision branches from original BF16 master weights. The all-INT4 model is the initial executable state, but binary weights are quantized directly from the master rather than from already reconstructed INT4 values. This avoids an unintended second quantization of quantization error. Record this source policy in every checkpoint.

An MLP has matching INT4 and INT1 Gate/Up/Down branches whose outputs are added. A projection has INT4 and INT1 row or column slices assembled in original coordinate order. The final model stores each eligible weight in exactly one precision branch, with its actual codes/scales and necessary metadata. Do not retain the complete initial INT4 model alongside duplicate binary copies as the deployed representation.

Pack selected and complementary columns separately in sorted original order. When membership changes, both INT1 and INT4 Down/O branches can regroup. Rebuild affected branches from original masters and audit actual bytes. Existing binary memberships remain selected, but their reconstructed values may change through regrouping. INT4 rows of Gate/Up/Q/K/V have stable full-input grouping; their INT4 Down/O complements generally do not.

## 5. Meaning of average precision

Let P_Q be the number of original scalar weights in the seven eligible decoder matrices, P_1 the number assigned INT1, P_4 the number assigned INT4, and P_all the original model parameter count with tied weights counted once. Do not count padding or scale tensors as new original parameters.

The default target controls nominal code precision:

$$
P_Q=P_1+P_4,\qquad \bar b_Q=\frac{P_1+4P_4}{P_Q}=4-3\frac{P_1}{P_Q},\qquad \frac{P_1}{P_Q}=\frac{4-\bar b_Q}{3}.
$$

bar b_Q is average nominal bits per eligible weight. Thus 3.5 bits requires about 16.67% of eligible weights in INT1; 3 bits requires 33.33%; 2.5 bits requires 50%; and 2 bits requires 66.67%. These are scalar-weight fractions, not the unweighted average of layer or family channel fractions. Discrete structural actions introduce small rounding differences.

| Nominal target bits per eligible weight | INT1 weight fraction | INT4 weight fraction |
| --- | --- | --- |
| 4.0 | 0% | 100% |
| 3.5 | 16.67% | 83.33% |
| 3.0 | 33.33% | 66.67% |
| 2.5 | 50% | 50% |
| 2.0 | 66.67% | 33.33% |
| 1.0 | 100% | 0% |

These are illustrative settings, not a launched experiment grid. The user supplies the actual target(s).

Separately report real storage:

$$
\bar b_{\mathrm{eff},Q}=\frac{8B_Q}{P_Q},\qquad \bar b_{\mathrm{eff},\mathrm{model}}=\frac{8B_{\mathrm{model}}}{P_{\mathrm{all}}},\qquad \rho_{\mathrm{BF16}}=1-\frac{B_{\mathrm{model}}}{B_{\mathrm{BF16}}}.
$$

B_Q is registered bytes owned by mixed eligible modules, including all metadata; B_model is total registered model bytes; B_BF16 is original registered bytes; bar b_eff,Q and bar b_eff,model are effective bits per original eligible/model weight; and rho_BF16 is whole-model saving relative to the original checkpoint tensors. Fixed buffers are included in bytes but not artificially added to the parameter denominator.

With full groups and no extra metadata, INT4 costs 4.5 effective bits per weight and INT1 costs 1.5 because both formats store one FP32 scale per 64 weights. Therefore eligible effective storage is approximately nominal precision plus 0.5 bits, with additional padding/indices. Protected BF16 embeddings and other state further affect the whole-model value. A nominal 2.5bit run must not be labeled a 2.5bit whole-model deployment.

For `effective_model`, `target_avg_bits` instead denotes bar b_eff,model. The corresponding target may lie outside [1,4] and must be checked against actual achievable storage. The all-INT4 model may exceed 4 effective whole-model bits; the all-INT1 eligible model still has protected high-precision state. Reject unreachable targets explicitly. Do not silently switch budget modes.

## 6. Calibration and current-model DEU relevance

Use independent training-side calibration for ARC-C, ARC-E, BoolQ, HellaSwag, OBQA, PIQA, SIQA and Winogrande. Preserve seed 0, up to 64,000 input tokens per task across all options, maximum sequence length 512, existing context/continuation encoding and answer-preserving truncation. BoolQ includes its passage. Preserve complete-question fit/selection separation: three of every four questions for fit and the existing complete-question selection pool capped at 64 options.

Use one fixed deterministic answer-prediction position per fit option, selected by the existing position rule and shared across layers/rounds. Score aggregation is a uniform mean across those sampled fit-option positions. The task objective still uses complete answer continuations and complete option groups.

$$
p_n=\mathcal P_n[(2654435761n+104729)\bmod|\mathcal P_n|].
$$

n is the stable zero-based fit-option ordinal; P_n is that option's ordered eligible answer-prediction-position list under the established token/label alignment; p_n is the chosen position; vertical bars denote list length; and mod denotes integer remainder. Require nonempty lists and disjoint nonempty fit/selection roles.

For each round t, on the actual committed student Q^(t-1), form:

$$
v_t(c\mid x)=\sum_{p\in\mathcal T^{\mathrm{ans}}_{x,c}}\log P_{Q^{(t-1)}}(s_{x,c,p}\mid s_{x,c,<p}),\qquad \mathcal M_t(x)=v_t(c^*(x)\mid x)-\log\sum_{c\ne c^*(x)}\exp v_t(c\mid x).
$$

x is a fit question; c is an answer option and c* its gold option; s denotes tokens, p their positions and <p the token prefix; T_ans contains supervised continuation-token positions; P is token probability; v_t is full-continuation loglikelihood; and M_t is the gold-versus-alternatives margin. At t=1 the student is all INT4, not BF16.

The first existing forward pass computes current likelihoods and margin coefficients. The second forward/backward pass captures current module inputs, intermediate activations and output gradients. Preserve original rank-128 Down/O FP32 randomized SVD factors, up to 16 oversampling directions, two power iterations and seed 0:

$$
D^0_{\ell f}\approx U_{\ell f}\Sigma_{\ell f}V_{\ell f}^{\top},\qquad g_{\ell f}=\frac{\partial\mathcal M_t}{\partial y_{\ell f}},\qquad a_{\ell f i}^{(t)}=\mathbb E_F\left[|\sigma_{\ell f i}(v_{\ell f i}^{\top}z_{\ell f}^{(t)})(u_{\ell f i}^{\top}g_{\ell f}^{(t)})|\right],\qquad \bar a_{\ell f i}^{(t)}=\frac{a_{\ell f i}^{(t)}}{\max(\sum_j a_{\ell f j}^{(t)},\epsilon)}.
$$

ell indexes a decoder layer. For this equation f denotes the complete MLP or Attention module: D^0 is its original BF16 Down or O matrix; U, Sigma and V are fixed SVD factors; i/j index retained singular directions; sigma_i is a singular value; u_i/v_i are singular vectors; and top means transpose. z is current pre-Down/pre-O activation, y is current full module output before residual addition, and g is its current task-margin gradient at the sampled position. E_F averages sampled fit positions; a is current DEU relevance; bar a is its within-module normalization; and epsilon=10^-30. Zero relevance stays zero.

Capture both precision branches when reconstructing intermediate activations in original order. Gradients must propagate through frozen INT4 as well as INT1 linears using their current reconstructed execution weights. No gradient updates codes, scales, SVD factors or model parameters. Preserve native packed forward behavior; any fused path without autograd needs a calibration-only input-gradient rule and a reliable cleanup path.

## 7. Score actual INT4-to-INT1 candidates

Apply exactly the V16.2 two-term score:

$$
S_{\ell f j}^{(t)}=\mathbb E_F[\|\delta y_{\ell f j}^{(t)}\|_2^2]+d_\ell\,\mathbb E_F\left[\sum_i\bar a_{\ell f i}^{(t)}(u_{\ell f i}^{\top}\delta y_{\ell f j}^{(t)})^2\right].
$$

Here f labels a candidate family MLP, QK or VO; j is a still-INT4 candidate ID; delta y is its module-output perturbation proxy; d_ell=2560 is the module output width; and the 2-norm is Euclidean norm. QK/VO use the complete Attention module's O basis and relevance. The output-error and DEU coefficients remain 1; the separate gradient-direction-error coefficient remains 0. Gradients still enter relevance.

For an MLP candidate, compare its current INT4 contribution to its proposed binary contribution on the same current input:

$$
\delta y_{\ell M j}=D_{\ell}^{\mathrm{cur}}[:,j]z_{\ell j}^{(4)}-D_{\ell}^{(1,\mathrm{proxy})}[:,j]z_{\ell j}^{(1)},\qquad z_{\ell j}^{(b)}=\operatorname{SiLU}((G_{\ell j}^{(b)}x_M))(U_{\ell j}^{(b)}x_M),\quad b\in\{1,4\}.
$$

M denotes the MLP family; x_M is cached current MLP input; G and U here are Gate/Up rows, distinct from SVD factors; b is weight precision; z_j^(4) is the current still-INT4 neuron's gated activation; z_j^(1) is the proposed activation; D_cur is current effective Down; and D^(1,proxy) uses the original-order binary grouping proxy. Slicing [:,j] selects a column. Do not reuse BF16-versus-INT1 scores or score from an untouched BF16 input distribution.

For QK, form proposed-minus-current projection perturbations from INT4 rows to binary rows, and propagate them through cached q/k norm, native RoPE and the masked-softmax Jacobian exactly as in V16.2. Keep all GQA-shared head effects. The current effective O matrix includes both INT4 and INT1 branches. This remains a first-order QK proxy, not an exact candidate Attention forward.

Specifically, for sampled query position p and causally visible key position s:

$$
\Delta q_p=\mathcal R_pJ_N(q_p^0)(\Delta W_Qx_{A,p}),\qquad \Delta k_s=\mathcal R_sJ_N(k_s^0)(\Delta W_Kx_{A,s}),\qquad \Delta L_{ps}=\frac{\Delta q_p^{\top}k_s+q_p^{\top}\Delta k_s}{\sqrt{d_h}},\qquad \Delta A_{ps}=A_{ps}\left(\Delta L_{ps}-\sum_u A_{pu}\Delta L_{pu}\right),\qquad \Delta z_p=\sum_s\Delta A_{ps}V_s^{\mathrm{cur}},\qquad \Delta y_{QK}=W_O^{\mathrm{cur}}\Delta z_p.
$$

Head indices are suppressed: apply these expressions to all query heads sharing the selected K coordinate and concatenate their changes in original order. x_A is cached Attention input; q^0/k^0 are cached raw norm inputs; q/k are current normalized and rotated vectors; R_p/R_s are native positional RoPE maps; Delta W_Q/Delta W_K are selected INT4-to-binary row changes; L is the scaled attention logit; A is the current masked probability; u indexes visible keys like s; V_cur is current value projection output; and Delta z/Delta y are intermediate/module-output changes. Reconstruct current probability rows once from cached native states with the original scale and mask. Disallowed keys contribute zero.

Use the analytic native RMSNorm direction:

$$
\rho(w)=\sqrt{w^{\top}w/d_h+\epsilon_N},\qquad J_N(w)v=\gamma\odot\left(v/\rho(w)-w(w^{\top}v)/(d_h\rho(w)^3)\right).
$$

w is a raw head vector; v here is a perturbation direction, distinct from an SVD right vector; gamma and epsilon_N are the native q/k norm gain and epsilon; rho is the RMS denominator; and odot denotes elementwise multiplication. This cached arithmetic introduces no autograd call. Ignore higher-order norm/softmax effects and the Delta q times Delta k product, and retain the first-order-proxy label for finite binary changes.

For VO, use current probabilities, the proposed V-row change, and the proposed O-column change. Retain the V/O interaction:

$$
\Delta V_s=\Delta W_Vx_{A,s},\qquad \Delta z_p=\sum_s A_{ps}\Delta V_s,\qquad \Delta y_{VO}=W_O^{\mathrm{cur}}\Delta z_p+\Delta W_O^{\mathrm{proxy}}(z_p+\Delta z_p).
$$

W_O_cur is current effective O; z_p is cached native pre-O activation; Delta W_V is the selected V-row weight change; Delta V_s is the value-vector change; Delta z_p is the concatenated head-output change under current probabilities; and Delta W_O_proxy is proposed binary minus current INT4 O-column weight under the stated proxy grouping. The score is quadratic, so a consistent reversal of the entire output-perturbation sign is immaterial.

Like V16.2, final selection uses individual candidate scores, not V16.1 joint-package optimization. Full original-order binary Down/O proxy groups can differ from deployed selected-column groups. V17 also introduces INT4-complement regrouping. These changes to old INT1/remaining INT4 weights are not fully represented by a single-neuron proxy. Audit them and label this limitation; the next round observes the actual repacked model. Do not claim exact marginal loss or silently add joint-package costs to compensate.

## 8. Uniform allocation and the 32-round precision schedule

Preserve common progress theta across families and uniform counts across layers:

$$
k_M(\theta)=\lfloor m\theta\rfloor,\qquad k_{QK}(\theta)=\lfloor n\theta\rfloor,\qquad k_{VO}(\theta)=\lfloor n\theta\rfloor,\qquad 0\le\theta\le1.
$$

k values count cumulative binary candidates per layer; m=9728 is MLP width; n=1024 is shared Attention-coordinate width; floor rounds down; and theta is a scanned allocation coordinate. The per-layer newly selected count is the new cumulative count minus the previous one. Scores select identities within each layer/family; no adaptive inter-layer quotas or soft bounds are added.

For the homogeneous backbone, count binary scalar weights exactly:

$$
P_1(\theta)=\sum_{\ell=0}^{L-1}\left[3d_\ell k_M(\theta)+(R+1)d_\ell k_{QK}(\theta)+(R+1)d_\ell k_{VO}(\theta)\right],\qquad P_Q=\sum_{\ell=0}^{L-1}\left[3d_\ell m+2(R+1)d_\ell n\right].
$$

L=36 is decoder-layer count; d_ell=2560 is hidden width; and R=4 is the GQA sharing factor. Three MLP projections contribute per neuron; each QK/VO coordinate includes four Q/O slices plus one shared K/V slice. This counts each original scalar once.

In default nominal mode, use a linear precision schedule:

$$
\bar b_{Q,t}^{\mathrm{target}}=4-(4-b_*)\frac{t}{T},\qquad T=32,\qquad \delta_Q=0.01.
$$

b_* is requested nominal final average bits per eligible weight, in [1,4]; t is the round; T is total rounds; and delta_Q is allowed undershoot in bits per eligible weight. Choose the smallest theta not below its previous value satisfying target-minus-delta_Q through target, clipped below at 1. Scan all distinct common-progress count tuples and record exact P_1/P_Q. At b_*=4, retain the all-INT4 baseline without unnecessary downgrade rounds. Other runs use fresh all-INT4 initialization independently.

In `effective_model` mode, interpolate from the measured all-INT4 effective whole-model bits to the requested final effective bits over 32 rounds. Scan the complete exact byte curve: column padding makes it potentially nonmonotone. Use a separately recorded effective tolerance of 0.02 bits per original parameter. Reserve up to 1 MiB within that tolerance for serialization, verify both registered and serialized limits, and reject targets whose interval or nested schedule is infeasible. No nominal-mode guarantee should be reported as an effective-mode guarantee.

$$
b_{\mathrm{eff},t}^{\mathrm{target}}=b_{\mathrm{eff},0}+\frac{t}{T}(b_*-b_{\mathrm{eff},0}),\qquad B_t^{\min}=\left\lceil\frac{(b_{\mathrm{eff},t}^{\mathrm{target}}-\delta_{\mathrm{eff}})P_{\mathrm{all}}}{8}\right\rceil,\qquad B_t^{\max}=\left\lfloor\frac{b_{\mathrm{eff},t}^{\mathrm{target}}P_{\mathrm{all}}}{8}\right\rfloor-H,\qquad \delta_{\mathrm{eff}}=0.02,\qquad H=\min(1048576,\lfloor0.001B_{\mathrm{BF16}}\rfloor).
$$

Here b_eff,0 is measured initial all-INT4 effective model bits; b_* is the final target in this explicitly selected mode; B_t_min/B_t_max bound registered bytes; delta_eff is the permitted effective-bit undershoot; and H is the serialization reserve in bytes. Require the reserve to fit inside the tolerance band. Choose the smallest nondecreasing theta with actual bytes inside this interval; fail explicitly if none exists. At final save, serialized bytes must yield effective bits between b_*-delta_eff and b_*.

After count allocation, select the lowest-scoring remaining candidates, using original IDs as stable tie-breakers. Masks are nested. Some scheduled rounds may add no candidates due to rounding; report them honestly.

## 9. Exact mixed INT4/INT1 storage

For group size g=64 and precision b in {1,4}, define group bytes and packed-matrix bytes:

$$
q_b=gb/8+4,\qquad B_b(n_o,n_i)=n_o\left\lceil n_i/g\right\rceil q_b,\qquad q_1=12,\quad q_4=36.
$$

n_o/n_i are output/input widths; ceiling rounds up; q_b includes codes and one FP32 scale; and B_b counts padding and scales, excluding separately listed membership metadata. Empty branches own no packed tensor bytes.

For k binary neurons in one MLP:

$$
B_M(k)=2k\left\lceil d/g\right\rceil q_1+2(m-k)\left\lceil d/g\right\rceil q_4+d\left\lceil k/g\right\rceil q_1+d\left\lceil(m-k)/g\right\rceil q_4+I_M(k).
$$

d is that layer's hidden width; m its intermediate width; and I_M is all persisted MLP membership metadata. The first two terms are Gate/Up INT1/INT4 rows; the next two are the corresponding Down columns. A design persisting only k INT32 selected indices has I_M=4k. Count extra buffers if the executable implementation adds them; do not subtract metadata based on an assumed representation.

For a mixed projection with k selected rows or columns:

$$
B_{\mathrm{row}}(n_o,n_i,k)=B_1(k,n_i)+B_4(n_o-k,n_i)+I_{\mathrm{row}},\qquad B_{\mathrm{col}}(n_o,n_i,k)=B_1(n_o,k)+B_4(n_o,n_i-k)+I_{\mathrm{col}}.
$$

I_row/I_col count actual gather/scatter indices. If both selected and complementary indices are stored as INT32, their combined sizes are 4n_o bytes for a mixed row projection and 4n_i for a mixed column projection. At the all-INT4 endpoint, a plain packed projection can omit such indices; use its actual measured storage. Also count each layer's separate semantic QK/VO membership buffers, without duplicating shared K/V weights.

Build storage tables from executable module ownership and check them at zero/full selection and group boundaries. Add unchanged registered state once, deduplicate tied storage, and keep serialized headers separate. Nominal mode enforces its precision interval and reports actual bytes; an optional extra byte cap is a distinct hard constraint, not automatically satisfied by nominal precision. Effective mode enforces the selected physical budget. Neither mode includes calibration masters/caches in deployment storage.

## 10. One round and computation contract

1. Start from the committed mixed INT4/INT1 state and verify its masks/fingerprints.
2. Refresh full-option likelihoods and margin coefficients in the existing first pass.
3. Run the existing shared forward/backward capture through both packed precisions; refresh module gradients and DEU relevance.
4. Recompute remaining INT4-to-INT1 scores from cached current states, using the two-term score only.
5. Determine uniform family counts from the selected precision-budget mode and add the lowest-scoring remaining candidates.
6. Rebuild affected INT4 and INT1 branches from original masters, verify masks/geometry/protected tensors and audit actual precision/storage before committing.
7. Measure original-teacher choice KL on the existing diagnostic schedule. Keep it diagnostic, without a KL acceptance gate.
8. Atomically save the committed round; use this actual repacked model in the next round.

For N_F fit options, each importance refresh retains 2N_F whole-model forwards and N_F backwards. N_F is the fit-option count. Quantizing initial weights, original weight SVDs, local projection arithmetic and repacking are additional computation, not additional whole-model calibration passes. Existing teacher extraction, diagnostics and final evaluation are counted separately. No candidate model/Attention forward or extra backward is introduced. Record total runtime and peak memory; 32 refreshes still require substantial calibration work.

## 11. Evaluation and scientific controls

Use the established official zero-shot continuation-likelihood evaluation splits and encoding, with no chat template or generated chain of thought. Preserve both accuracy and accuracy normalized. Report task-conditioned results and cross-task transfer separately. Evaluation labels never determine masks, targets or hyperparameters.

For every result, report: budget mode; requested/actual nominal eligible bits; effective eligible/model bits; actual INT1 scalar fraction; INT4/INT1 counts for every layer/family; registered/serialized bytes; saving relative to BF16 and the all-INT4 baseline; all-INT4 task scores; model-pass counts; wall time; peak memory; calibration/source fingerprints; and convergence/round state. Include no pending score as a result.

At matched exact deployment bytes and the same representation, compare random candidate selection, activation-norm selection, output-error-only selection and output-plus-DEU selection. Separate the contribution of current-state refresh with a frozen-statistics control. Comparisons against CMPQ must include its codebooks, outlier representation and protected state in total bytes, and distinguish its non-uniform 2/3/4bit quantizer from this symmetric INT4/INT1 representation. A lower nominal branch bit count alone is not evidence of better compression or quality.

V17 does not assume that an INT4 starting point prevents collapse at high binary fractions. Binary expressivity, proxy grouping, INT4-complement regrouping and first-order QK approximation remain limitations to measure.

## 12. Required checks and planned implementation ownership

- Verify all-INT4 packed weights and outputs against the project's signed INT4 reference, including zero groups and padding; validate all-INT1 and mixed endpoints separately.
- Verify no eligible BF16 fallback or duplicate persistent all-INT4 master remains in the deployed model.
- Verify INT4-to-INT1 perturbation scores against small explicit references and confirm the removed gradient-direction term is absent.
- Verify current all-INT4/mixed gradients and DEU relevance, packed input derivatives and unchanged production model-pass counts.
- Verify GQA coordinate sharing, full-dimensional native normalization/RoPE, sorted identities and protected-tensor invariance.
- Verify nominal counts analytically and storage tables against wrappers at group boundaries, including both precision complements and every index buffer.
- Verify target-mode validation, exact two-sided tolerances, feasible endpoints, nested masks and explicit failure for unreachable effective targets.
- Verify round recovery, source/configuration identity, strict mixed-precision checkpoint loading, native FP32 runtime buffers and output equivalence after reload.
- Verify serialized deployment bytes independently; no accuracy or speedup claim follows from functional checks.

The standalone method is in `methods/stripv17/`, the public entry is `run_stripv17.py`, launch configuration is `cmd/stripv17_reasoning/run_int4_int1.sh`, and focused checks are in `tests/test_stripv17.py`. `core/lowbit.py` supplies INT1 packing; INT4 reuses the existing signed-nibble reference and the dynamic-M packed kernel in `accel/v14_w4a16.py` through a version-local wrapper. Both precision kernels and frozen input derivatives passed CUDA reference checks.

Use a distinct algorithm identity such as `v17_int4_init_progressive_int1_output_deu_v1`, a new mixed INT4/INT1 format identity, and a dedicated committed-round state. Reject V16.x BF16/INT1 checkpoints as V17 resumes. Artifacts use `stripv17_int4_int1` under the established outputs/logs/NPZ roots; report names include budget mode and target bits. English live reports belong in `docs/reports/`; requested production GPU jobs run in tmux. Do not change running V16.x source snapshots.

Validation records are in `logs/verification/stripv17/`. The implemented default CLI targets are `--avg-bits 3 2 --budget-mode nominal_quantized`; these are distinct from the historical BF16 storage-saving ratios. Launch requested production experiments in tmux and record progress in their own reports.

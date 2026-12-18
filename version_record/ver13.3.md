# v13.3: Group-dot INT4 kernels and fused branch addition

## Identity and status

Current V13 specification; measured attention/latency pilot plus optional production backends. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Compare tile dequantization before GEMM, per-group dot products followed by scales, and fused addition of the BF16 branch in the INT4 Down output store. The pilot combines Qwen3-4B, MLP INT4 fraction 0.5 and attention-group removal 0.25. Pilot weights were constructed with a reduced randomized-SVD calibration, not reconstructed from historical production memberships. Therefore its latency result is not a production accuracy result. The full current V13 document below also specifies the unchanged base methods and optional pruning extension.

## Evidence

- [logs/launches/stripv13/v13_attention25_mlp50_groupdot_20261217_225530](../logs/launches/stripv13/v13_attention25_mlp50_groupdot_20261217_225530)
- [accel/group_dot.py](../accel/group_dot.py)
- [accel/benchmark_attention.py](../accel/benchmark_attention.py)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

## Complete current specification

# STRIPv13: implementation, mathematical foundations, and experimental protocol

This document specifies the V13 implementation in this repository. It distinguishes mathematical identities, implementation invariants, modeling assumptions, and empirical claims. It describes the code that runs the experiments, rather than an idealized version of the algorithm.

V13 combines task-specific, training-free MLP compression, evaluation through the local GISP likelihood harness, and accelerated inference adapters. Its compression methods reuse the V11 channel-allocation policy and the latest V12 progressive component-allocation policy. V13 has its own entry point and result directories.

**Scope:** the default experiment series compresses MLP weights and retains the original attention. An optional, implemented extension now physically prunes attention head groups after ratio-method MLP compression; see Section 17. Normalization, embeddings, the LM head, and retained attention weights preserve their original precision. Existing runs without the new option retain their original behavior.

## 1. What is being tested

V13 separates three questions:

1. **Representation:** can the frozen MLP be represented with fewer weight-storage bytes while retaining task accuracy?
2. **Selection:** does adaptive channel/component precision allocation improve the accuracy–memory tradeoff relative to uniform MLP quantization?
3. **Execution:** do fused packed-weight kernels improve inference under the measured workload?

These are different claims. Lower storage does not prove lower latency; a good reconstruction score does not prove preserved answer accuracy; agreement with another evaluator does not prove that evaluator's templates are correct.

| Method name | Compression unit | Execution representation | Final precision policy |
| --- | --- | --- | --- |
| `ratio` | Original intermediate channel | Two complete narrow MLPs whose outputs are added | Global INT4 channel fraction 0.1, 0.3, 0.5, 0.7, or 0.9; other channels BF16 |
| `activation` | Singular component of each Gate/Up/Down matrix | Grouped, quantized SVD factors | Global component counts: one third BF16, one third INT8, one third INT4 |
| `semantic` | Same singular components | Same SVD execution | Same counts, using a content-position energy heuristic |
| `sensitivity` | Same singular components | Same SVD execution | Same counts, using measured per-component reconstruction losses |
| `baselinebf16` | All MLP matrices | Original dense matrices | BF16 |
| `baseline8bit` | All MLP matrices | Groupwise INT8 matrices | INT8 weights with BF16 activations |
| `baseline4bit` | All MLP matrices | Groupwise packed INT4 matrices | INT4 weights with BF16 activations |

There is no gradient-based training, LoRA adaptation, learned prompt, or trained classifier. Each model/task/method combination constructs its own representation. Separately compressed task models are not evidence for a single shared multitask checkpoint.

## 2. Source map

| Source | Responsibility |
| --- | --- |
| [run_stripv13.py](../run_stripv13.py) | V13 entry point, model loading, guide preparation, method dispatch, final outputs |
| [stripv13_eval.py](../methods/stripv13/stripv13_eval.py) | GISP task loading, requests, likelihood scores, accuracy and resource measurement |
| [stripv11_select.py](../methods/stripv11/stripv11_select.py) | Format categories, SVD statistics, channel scores, guide capture |
| [stripv11_budget.py](../methods/stripv11/stripv11_budget.py) | Bounded global channel allocation and budget-preserving retries |
| [stripv11_layers.py](../methods/stripv11/stripv11_layers.py) | Split MLP, fixed BF16 matrices, packed INT4 matrices, physical tensor-byte accounting |
| [stripv11_runtime.py](../methods/stripv11/stripv11_runtime.py) | Ratio-method calibration, selection, verification and final evaluation |
| [stripv12_runtime.py](../methods/stripv12/stripv12_runtime.py) | Component losses, global equal-thirds allocation and progressive execution |
| [mlp_baselines.py](../mlp_baselines.py) | Baseline MLP conversion and INT8 representation |
| [accel/integration.py](../accel/integration.py) | Temporary accelerated-module substitution and restoration |
| [accel/w4a16.py](../accel/w4a16.py), [accel/split_mlp.py](../accel/split_mlp.py) | Packed INT4 GEMM, fused Gate/Up and SwiGLU execution |
| [accel/component.py](../accel/component.py) | INT8 and SVD-factor dequantization/GEMM kernels |
| [stripv13_plots.py](../methods/stripv13/stripv13_plots.py), [stripv13_resources.py](../methods/stripv13/stripv13_resources.py) | Version-filtered accuracy and resource comparisons |
| [cmd/stripv13_reasoning/launch.py](../cmd/stripv13_reasoning/launch.py), [worker.py](../cmd/stripv13_reasoning/worker.py) | tmux launch, queueing and job completion checks |

The GISP harness is imported from `../GISP/modules/eval/lm-evaluation-harness`, whose package version is 0.4.2. V13 uses that checkout's task definitions and functions directly. This is a checkout-specific alignment, not a promise of equivalence with every later lm-eval release.

## 3. Notation and the common MLP model

Let the hidden width be d and intermediate width be m. PyTorch linear weights have shapes:

- Gate and Up: m × d.
- Down: d × m.
- Input batch X: T × d, where T denotes flattened visible token positions.

Using row-vector notation, a bias-free gated MLP is

$$
G=\operatorname{SiLU}(XW_g^T),\qquad
Z=G\odot(XW_u^T),\qquad
Y=ZW_d^T.
$$

Biases, when present in a supported split MLP, are included in the corresponding branch inputs, and the original Down bias is added once after summing branches. The pure-quantization baseline converter currently requires bias-free MLP projections.

For a single position, the output can be written as

$$
y=\sum_{j=1}^{m}z_j W_d[:,j].
$$

This additive output-contribution view motivates both channel selection and component reconstruction scoring. It does not make the complete transformer linear: the gate, normalization, residual paths, attention and subsequent layers remain nonlinear or input-dependent.

## 4. Data roles and calibration

### 4.1 Deterministic roles

The seed is 25252. The ratio method shuffles the canonical training split and uses the following disjoint positions:

| Role | Shuffled training indices | Size |
| --- | --- | --- |
| Guide | `[0, 16)` | 16 examples |
| Search | `[16, 528)` | 512 examples |
| Verification | `[528, 656)` | 128 examples |
| Official evaluation | Separate task-specified test/validation split | Complete split |

The three SVD methods use the 16 guide examples, without the ratio method's search/verification acceptance loop.

These are dataset-index roles. They do not prove that benchmark texts contain no cross-split duplicates. Official evaluation examples are not used to fit scores, choose candidate channels, select clipping, or allocate precision. Repeated research decisions made after viewing test results would still constitute a separate source of test-set adaptation.

### 4.2 Guide input construction

For each guide example, V13 asks the GISP task to construct its candidate requests, identifies the correct candidate, and tokenizes its context concatenated with its continuation. This is teacher forcing on labeled training data. It is used to observe activations, not to optimize weights.

Guide tokenization uses `add_special_tokens=False`, batch size 1, and retains the last L tokens:

| Task | L |
| --- | ---: |
| ARC-Challenge / ARC-Easy | 200 |
| BoolQ | 900 |
| HellaSwag | 360 |
| OpenBookQA | 128 |
| PIQA | 240 |
| Social IQA | 128 |
| WinoGrande | 240 |

These limits apply to calibration only. Official evaluation uses GISP HFLM's tokenizer behavior and inferred context limit. Guide tokenization is not itself identical to HFLM's context/continuation boundary encoding. Correct-answer teacher forcing may also produce a different activation distribution from unlabeled prompts or all-candidate calibration; its adequacy is an empirical assumption.

## 5. Ratio method: exact channel partition before quantization

### 5.1 Architecture and proof of equivalence

Partition the intermediate channel indices into disjoint sets B and Q with B ∪ Q = {1,…,m}. Assign B to BF16 and Q to INT4. Each branch contains its own Gate, Up and Down projections:

$$
y_B=\operatorname{MLP}_B(x),\qquad
y_Q=\operatorname{MLP}_Q(x),\qquad
y=y_B+y_Q.
$$

**Proposition 1 — exact unquantized decomposition.** If branch weights are slices of the original weights, the split MLP equals the original MLP in exact arithmetic.

**Proof.** Gate and Up act independently on each intermediate coordinate. Selecting their matching rows therefore produces exactly the corresponding entries of z. Selecting the same columns of Down gives

$$
y_B+y_Q
=\sum_{j\in B}z_jW_d[:,j]+\sum_{j\in Q}z_jW_d[:,j]
=\sum_{j=1}^{m}z_jW_d[:,j]=y.
$$

Matched Gate/Up biases remain associated with their coordinates. Adding the original Down bias once preserves the biased case. ∎

The runtime tests this construction in FP32 before quantization, using a default relative squared-error tolerance of 10^-6. Separate BF16 GEMMs and output addition can introduce rounding differences, so this identity is not a bitwise-equality guarantee for low-precision execution.

**Important consequence:** no channel is removed, and the two widths sum to m. Ignoring padding, their combined projection work remains proportional to 3dm. The ratio method primarily changes storage precision and execution organization, rather than reducing the number of logical MLP channels or multiply-adds.

### 5.2 Why quantization can change the output

For perturbations ΔW_g, ΔW_u and ΔW_d, the first-order variation is approximately

$$
\delta y\approx W_d\,\delta z+\Delta W_d\,z,
$$

$$
\delta z\approx
\operatorname{diag}(u)\operatorname{diag}(\operatorname{SiLU}'(g))\Delta W_gx
+\operatorname{diag}(\operatorname{SiLU}(g))\Delta W_ux.
$$

Here g and u denote preactivation column-vector Gate and Up outputs. This explains why weight magnitude alone is insufficient: input activity, gate derivatives and Down projection amplification all affect the error. The current selection heuristics approximate parts of this dependence; they do not compute this complete Jacobian or a Hessian.

### 5.3 Format-associated component evidence

The ratio selector builds a vocabulary-level format set using newline tokens, tokens whose stripped text is `:`, and a fixed explicit stopword list. Special tokens are excluded from this set. Negation is deliberately absent from the listed stopwords. The reference consists of 512 seeded vocabulary IDs.

For a unit direction v in hidden space, static association is

$$
S_F(v)=\frac1{|F|}\sum_{t\in F}(\bar e_t^Tv)^2,
\qquad
R(v)=\frac{S_F(v)}{S_{\mathrm{reference}}(v)+\epsilon},
$$

where $\bar e_t$ is the normalized embedding of token t.

Contextual component energies retain the actual gated activity. With

$$
W_u=U\Sigma V^T,
$$

an Up component's energy at x is estimated as

$$
E_i^u(x)=\sigma_i^2(x^Tv_i)^2
\sum_j U_{ji}^2G_j(x)^2.
$$

For Down, with SVD $W_d=\widetilde U\widetilde\Sigma\widetilde V^T$,

$$
E_i^d(z)=\widetilde\sigma_i^2(z^T\widetilde v_i)^2.
$$

Up uses its input-side hidden-space directions for static embedding association; Down uses its output-side hidden-space directions. This keeps the embedding comparison in dimension d.

The selector combines format-position energy, enrichment and cross-example stability. Defaults are coverage 0.8, minimum enrichment 1.0 and minimum stability 0.0. The code's historical name `protected` denotes selected format-associated directions; it does **not** imply that the corresponding channels necessarily stay BF16. They subsequently help rank channels toward the INT4 branch.

Guide positions are deterministically sampled from format and other visible positions, with at most 16 positions per example and 256 per layer. Population-restoring weights are used for overall energy estimates. Format energies are conditional means over the selected format positions.

### 5.4 Mapping SVD evidence to original channels

For channel j, the fractions of Up and Down squared singular-weight energy associated with selected format directions are

$$
a_j^u=
\frac{\sum_{i\in F_u}\sigma_i^2U_{ji}^2}
{\sum_i\sigma_i^2U_{ji}^2+\epsilon},
\quad
a_j^d=
\frac{\sum_{i\in F_d}\widetilde\sigma_i^2\widetilde V_{ji}^2}
{\sum_i\widetilde\sigma_i^2\widetilde V_{ji}^2+\epsilon},
$$

$$
a_j=(a_j^u+a_j^d)/2.
$$

The channel's squared output-contribution norm is

$$
C_j(x)=z_j(x)^2\|W_d[:,j]\|_2^2.
$$

Its selection score is $a_j\,\mathbb E[C_j\mid\text{format position}]$. Channels are ranked in descending order, and the highest-ranked channels enter the INT4 branch. If this format-supported signal has no positive mass, the ranking falls back to overall contribution energy.

The layer priority is

$$
p_\ell=
\frac{\sum_j a_j C_{j,F}}
{\sum_j(C_{j,F}+C_{j,\mathrm{all}})+\epsilon}.
$$

**Hypothesis, not theorem:** format-associated channels may tolerate lower precision while content-critical behavior is preserved. Association is neither causality nor a guarantee of semantic dispensability. High format contribution is also not the same as low total contribution; the unsupported-signal fallback can rank high-energy channels first. Empirical search/verification therefore matters.

### 5.5 Global layer-adaptive allocation

For widths m_l and requested global INT4 fraction f, the target is

$$
K=\operatorname{round}\left(f\sum_\ell m_\ell\right).
$$

The launcher enables nearest-channel rounding. The recorded actual fraction can differ slightly from f. This is a global channel-count constraint, not a per-layer ratio or byte constraint.

Each layer receives a bounded count k_l. Bounds retain a positive width in both branches, normally at least 64 channels when compatible with the layer width. The allocator prefers 64-channel units when the target and bounds permit them, otherwise uses one-channel units. A bounded proportional allocation uses priorities p_l, then floors shares and distributes the integer remainder. If every priority is zero, allocation falls back to uniform weights.

**Proposition 2 — budget conservation.** For feasible inputs, the allocator returns

$$
\sum_\ell k_\ell=K
$$

while respecting all branch-width bounds.

**Proof sketch.** The bounded continuous shares are scaled to the target; flooring leaves an integer remainder. The allocator distributes that remainder only to layers below their upper bounds. Feasibility ensures sufficient capacity. Its final assertions check the exact sum and bounds. Retry proposals preserve the remaining suffix total, so induction over converted layers preserves the original global target. ∎

This proves feasibility and conservation, not optimal allocation for accuracy or latency.

### 5.6 Progressive conversion, candidate acceptance and fallback

Initial priorities come from one guide pass through the original model. Layers are then processed in numerical order. Before converting each layer, guide activations are recollected through the currently compressed prefix. Consequently, later-layer channel selection sees earlier quantization errors.

For each proposed width, candidates use clipping factors 1.0 and 0.99. Search evaluates complete candidate continuation scores on the 512-example training subset. Define option scores s, the original teacher's option distribution p = softmax(s_teacher), and q = softmax(s_candidate). Candidate comparison records cross-entropy, accuracy and

$$
D_{\mathrm{KL}}(p\|q).
$$

For HellaSwag, s is the character-normalized score used by the primary metric. These distributions are over candidate choices, not the entire next-token vocabulary.

Default normal acceptance requires finite scores, positive model-storage savings, local relative squared MLP error at most 0.05, accuracy no more than 0.01 below the original teacher subset score, and teacher KL at most 0.02. Verification uses the separate 128 training examples. Width retries reduce the current layer's allocation and transfer its remaining INT4 count to later layers while preserving the global target.

If no candidate passes normal quality acceptance, the implementation can select a **best-effort** candidate: candidates are ranked by search accuracy, teacher KL and local error, and a finite verification result is required. It still requires positive storage savings, but it need not satisfy the normal quality thresholds. The selected widths, fallback decisions and affected layers are recorded. If no eligible finite candidate exists, the run raises an error.

Therefore, thresholds are selection criteria, not unconditional guarantees for completed runs. Finite best-effort execution does not imply retained accuracy.

## 6. SVD methods: full-rank components with mixed precision

### 6.1 Representation and shapes

For a projection W with shape m × n, compute the reduced full-rank SVD

$$
W=U\Sigma V^T,\qquad r=\min(m,n).
$$

All r components are retained. For each precision b, let I_b contain the components assigned to b. The implemented projection is

$$
\widehat Y=
\sum_b
\left(X\widehat V_b\odot\widehat\sigma_b\right)\widehat U_b^T.
$$

The implementation stores rows of U^T and V^T, groupwise quantizes both factors at the component's assigned bit width, and stores singular values in BF16. Biases are added once.

For each group, intermediate shape is T × |I_b| and output shape is T × m. Gate, Up and Down are replaced independently; the original elementwise gate and nonlinear activation remain between the appropriate projections.

**Proposition 3 — exact source reconstruction.** With all source factors and singular values unquantized in exact arithmetic, the component sum reconstructs W and hence XW^T exactly. This is the SVD identity and distributivity over a partition of its r components. ∎

The actual all-BF16 SVD stage already rounds factors and singular values. It need not match the original dense BF16 computation, which has a different arithmetic order. The first SVD stage is therefore a meaningful control, not an identity check expected to yield bitwise equality.

### 6.2 Activation energy and its justification

For component i, define

$$
a_i(x)=\sigma_i x^Tv_i,\qquad
E_i=\mathbb E[a_i(x)^2].
$$

Because an exact SVD output direction u_i has unit norm,

$$
\mathbb E\|a_i(x)u_i\|_2^2=E_i.
$$

This is an exact statement about source component energy. Converting it into a quantization loss requires an additional assumption about quantization noise.

The `activation` proxy is

$$
L_i(b)=E_i\,2^{-2b}.
$$

The exponent is motivated by squared rounding error scaling with the square of a quantization step when step size scales approximately as 2^-b. This is a heuristic here: groupwise maxima, saturation, two-factor errors, BF16 rounding, and outliers are not modeled by this expression. Its nonzero BF16 proxy is not a measured BF16 error.

A useful implementation consequence is

$$
L_i(8)-L_i(16)=(2^{-16}-2^{-32})E_i,
$$

$$
L_i(4)-L_i(8)=(2^{-8}-2^{-16})E_i.
$$

Both are positive constants times E_i. Thus the activation method ranks components by the same energy at both downgrade steps; its final INT4 group is the lowest-energy third, and its BF16 group is the highest-energy third, with deterministic tie handling.

### 6.3 The semantic-position heuristic

The `semantic` method flags guide tokens as format-like using newline/colon text, the fixed stopword list, and an option-label pattern. This implementation-level detector differs from the ratio method's vocabulary catalog.

If both format and other positions exist,

$$
\rho_i=
\frac{\mathbb E[a_i^2\mid\text{other position}]}
{\mathbb E[a_i^2\mid\text{other position}]
+\mathbb E[a_i^2\mid\text{format position}]},
$$

with a 0.5 fallback for unavailable or zero-energy evidence. The loss proxy is

$$
L_i^{\mathrm{semantic}}(b)=
E_i(1+\lambda\rho_i)2^{-2b},\qquad\lambda=1\text{ by default}.
$$

This increases protection for components with relatively greater activity on non-format positions. Conditional means are used; rho is not the fraction of total corpus energy on content tokens when category frequencies differ.

**Hypothesis:** non-format-position energy is a useful proxy for semantic importance. The code does not identify a proven semantic subspace, use semantic annotations, or establish causal task importance. With lambda = 1, the weighting multiplier lies between 1 and 2, so this method can remain very similar to activation allocation.

### 6.4 Sensitivity: a measured per-component error

Let $\widehat u_i^{(b)}$ and $\widehat v_i^{(b)}$ be the dequantized factors, and let the stored singular value be $\widehat\sigma_i$. Define

$$
a_i=\sigma_i x^Tv_i,\qquad
\widehat a_i=\widehat\sigma_i x^T\widehat v_i.
$$

The sensitivity score is

$$
L_i(b)=\mathbb E\|a_i u_i-\widehat a_i\widehat u_i\|_2^2.
$$

**Proposition 4 — quadratic expansion.** This equals

$$
\mathbb E[a_i^2]\|u_i\|^2
+\mathbb E[\widehat a_i^2]\|\widehat u_i\|^2
-2\mathbb E[a_i\widehat a_i](u_i^T\widehat u_i).
$$

**Proof.** Expand the squared Euclidean norm and take expectations term by term. ∎

The implementation uses this expansion with FP64 accumulation to reduce cancellation, then clamps negative roundoff to zero. It measures each component's two-factor error on guide inputs and includes singular-value BF16 rounding. It is a local reconstruction score, not a gradient or Hessian sensitivity measure, and not the complete BF16 execution error.

### 6.5 Why component losses are not automatically additive

For component errors e_i,

$$
\mathbb E\left\|\sum_i e_i\right\|^2
=\sum_i\mathbb E\|e_i\|^2
+2\sum_{i<j}\mathbb E[e_i^Te_j].
$$

The current allocation uses the individual losses and ignores cross terms. Exact source SVD directions are orthogonal, but quantizing both factors can destroy the orthogonality needed for those cross terms to vanish.

Thus componentwise loss minimization is a surrogate. A conservative bound is

$$
\mathbb E\left\|\sum_i e_i\right\|^2
\le r\sum_i\mathbb E\|e_i\|^2,
$$

by Cauchy–Schwarz, but this can be loose and does not prove small downstream accuracy loss. Gate nonlinearities and interactions among projections introduce further dependencies.

### 6.6 Global equal-thirds progressive allocation

Pool all singular components across all MLP layers and all three projection types. Let their total count be N, required by the allocator to be divisible by three.

1. Start with every component assigned 16 bits.
2. Compute incremental proxy losses L_i(8) − L_i(16); downgrade the lowest-cost 2N/3 components to 8 bits.
3. Among those components only, compute L_i(4) − L_i(8); downgrade the lowest-cost N/3 components to 4 bits.

The final counts are exactly N/3 at each of 16, 8 and 4 bits. INT2 is not assigned. Lower-level helpers still contain legacy INT2 scoring and allocation code; these helpers do not define the current V13 policy. In particular, the older byte-budget allocator is not called by this path. A recorded `dense_int4_reference_bytes` value is a reference statistic, not an enforced storage cap.

**Proposition 5 — monotonicity and final quotas.** At stage threshold t in {16,8,4}, execution uses

$$
b_i^{(t)}=\max(b_i^{\mathrm{final}},t).
$$

Consequently, no component's assigned precision increases as t decreases, and the two downgrade steps produce the stated final counts. This follows directly from nested eligibility and the cardinalities above. ∎

Each stage is rebuilt from the same FP32 source factors retained in host memory. It does not quantize already-quantized 8-bit factors again to obtain 4-bit factors. The experiment isolates representations at successive precisions without accumulating requantization history.

### 6.7 What the greedy allocator can and cannot prove

For a fixed eligible set, selecting k independent actions with the smallest incremental losses minimizes their sum. An exchange argument proves this: replacing a selected larger-cost action with an unselected smaller-cost action cannot increase the objective.

This is a **one-step optimum for the surrogate**, conditional on the current eligible set. It is not a proof of global optimality across both stages.

Counterexample with N = 3, where a is the 16→8 incremental loss and d is the 8→4 incremental loss:

| Component | a | d |
| --- | ---: | ---: |
| A | 0 | 100 |
| B | 1 | 100 |
| C | 2 | 0 |

The greedy first stage selects A and B, giving final incremental cost 0 + 1 + 100 = 101. Selecting A and C first, then downgrading C to 4 bits, costs 0 + 2 + 0 = 2. Both satisfy equal final counts. Therefore, the current progressive policy can be far from the joint surrogate optimum.

Even a joint optimum of these per-component losses would not be a global optimum of transformer accuracy, because cross-component and downstream interactions remain.

## 7. Quantization formats and storage

### 7.1 Channel-branch and baseline INT4

For each output row and input group of 64 values, the INT4 reference computes

$$
s=\alpha\max|w|/7,\qquad
q=\operatorname{clip}(\operatorname{round}(w/s),-7,7),
\qquad \widehat w=sq.
$$

The clip factor alpha is 1.0 or 0.99 for ratio candidates and the baseline converter's default for pure INT4. A zero range uses a safe scale. Codes are stored as q + 8, with two nibbles per byte; scales are FP32. Input tails are padded to the group boundary.

For a matrix with n_out rows and n_in columns, registered packed storage is approximately

$$
n_{\mathrm{out}}\left\lceil\frac{n_{\mathrm{in}}}{64}\right\rceil(32+4)\text{ bytes}.
$$

For complete groups, this is 4.5 bits per weight including scales, not exactly 4 bits. Padding increases the effective cost further.

### 7.2 INT8 baseline

INT8 uses groups of 64, scale max|w|/127, signed rounded codes in [−127,127], and FP32 scales. Complete groups require 64 + 4 bytes: 8.5 effective bits per weight including scales.

### 7.3 SVD factor rows

Each singular component stores its two factor vectors at the same assigned bit width. Factor rows use 64-value groups. Their unsigned codes use offset 2^(b−1)−1; for 4 bits this is 7, whereas the original packed W4 branch uses offset 8. The two layouts are handled by different kernels and must not be interchanged.

For one component of a projection of shape m × n, the code's byte-cost model is

$$
C_i(b)=
\begin{cases}
(\lceil m/64\rceil+\lceil n/64\rceil)(8b+4)+2,&b\in\{4,8\},\\
2(m+n)+2,&b=16.
\end{cases}
$$

The final 2 bytes store its BF16 singular value. Projection biases and unaffected model tensors must be counted separately.

### 7.4 Equal component fractions are not equal bytes

Global one-third component counts do not imply one-third of storage at each precision. Components from different shapes have different costs, and their bit widths differ. Counts also do not imply equal compute or equal latency.

Full-rank SVD stores r(m+n) factor values rather than mn original matrix values. For m ≥ n, the factor-value ratio is

$$
\frac{r(m+n)}{mn}=1+\frac nm.
$$

It exceeds one before quantization and excludes singular values/scales. Mixed precision must compensate for this representation overhead. Storage savings therefore need to be measured; a full-rank factorization is not itself a compression proof.

For unclipped rounding with scale s and no overflow beyond the represented range, individual weight errors are bounded by approximately s/2. Clipping adds saturation error; two-factor reconstruction and BF16 rounding add other errors. This elementary bound does not establish a task-accuracy guarantee.

## 8. GISP-aligned likelihood evaluation

### 8.1 Exact call path

V13 uses the local task's `ConfigurableTask.fewshot_context`, `construct_requests`, `HFLM.loglikelihood`, and `process_results`. There are zero demonstrations and no applied chat template, including for the LLaMA 3.1 Instruct checkpoint. Calibration uses a separate backbone-only forward wrapper; official answer evaluation uses the actual causal LM and its unchanged vocabulary head.

For context c and candidate continuation a,

$$
s(c,a)=\sum_{t=1}^{|a|}\log p_\theta(a_t\mid c,a_{<t}).
$$

The sum scores continuation tokens, not context tokens. It uses teacher-forced likelihood rather than free generation or the probability of an isolated answer letter.

Tokenization is delegated to HFLM. Its pair encoder transfers trailing context spaces to the continuation, tokenizes the concatenation and context, and obtains the continuation suffix according to the local implementation. Prefix-token behavior, BOS handling, maximum length and truncation are inherited from this checkout. V13 does not apply the old per-task calibration length limit to official evaluation.

### 8.2 Metrics and the primary plotted score

Raw accuracy selects argmax_i s_i. This checkout's normalized accuracy selects

$$
\arg\max_i\frac{s_i}{\operatorname{len}(\text{choice}_i)},
$$

where `len` is Python string length: Unicode code points, not token count or encoded byte length.

V13 retains every task-defined `acc` and `acc_norm`. The primary `accuracy` field and comparison plots use HellaSwag `acc_norm` and raw `acc` for every other task. This is an explicit V13 presentation policy; it is not evidence that a particular GISP paper table used the identical metric selection.

The optional reported margin is the correct candidate score minus logsumexp of the other candidate scores, using the primary score vector. Search KL uses softmax over that same vector. Neither quantity is equivalent to full-vocabulary token-level KL.

### 8.3 Datasets and prompts

Counts below come from [the prepared task manifest](../logs/launches/stripv13/dataset_manifest.json). All examples in each task-specified evaluation split are retained; no custom deduplication is performed.

| V13 task | GISP task | Evaluation split | Evaluation N | Training N |
| --- | --- | --- | ---: | ---: |
| `arcc` | `arc_challenge` | test | 1,172 | 1,119 |
| `arce` | `arc_easy` | test | 2,376 | 2,251 |
| `boolq` | `boolq` | validation | 3,270 | 9,427 |
| `hellaswag` | `hellaswag` | validation | 10,042 | 39,905 |
| `obqa` | `openbookqa` | test | 500 | 4,957 |
| `piqa` | `piqa` | validation | 1,838 | 16,113 |
| `siqa` | `social_iqa` | validation | 1,954 | 33,410 |
| `winogrande` | `winogrande` | validation | 1,267 | 40,398 |

ARC and PIQA use `Question: ...\nAnswer:` contexts, scoring the actual candidate answer text. OpenBookQA uses its question stem followed by each candidate text. BoolQ includes the complete passage and question, with ` no` and ` yes` continuations.

HellaSwag constructs `activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize()`. It strips outer whitespace, replaces the WikiHow `[title]` marker, removes bracketed artifacts, and applies its duplicate-space replacement to context/endings. A prepared example is:

```text
context:
Roof shingle removal: A man is sitting on a roof. He

candidate continuation:
 is ripping level tiles off.
```

For WinoGrande, the blank splits the sentence. Each option is appended to the prefix and the common suffix is scored:

```text
context 1: Sarah was a much better surgeon than Maria so Sarah
context 2: Sarah was a much better surgeon than Maria so Maria
continuation for both:  always got the easier cases.
```

There is no `A/B` answer-letter prompt in this scoring formulation. The local WinoGrande task defines raw accuracy only.

### 8.4 Confirmed SIQA template defect

The local GISP SIQA YAML declares `doc_to_choice` as a list containing `{{answerA}}`, `{{answerB}}`, and `{{answerC}}`. In this checkout, `ConfigurableTask.doc_to_choice` returns list values directly instead of rendering each element as a template.

Direct inspection confirms that the evaluator receives these literal placeholder strings as choices, despite the dataset containing real answer text. The prepared manifest records the same literal continuations. This affects both official SIQA scoring and its correct-candidate calibration construction.

**Interpretation:** current SIQA results demonstrate execution of the local GISP implementation, but should not be treated as valid semantic SIQA benchmark scores. Matching GISP's evaluator cannot detect a defect shared by both sides. A correction would require a separately identified protocol/run and regeneration of affected calibration/evaluation results; existing SIQA values must not be silently relabeled as corrected results.

## 9. Why local reconstruction is not an accuracy proof

Let s be a teacher's candidate score vector and $\widehat s$ the compressed vector. If the teacher's winning margin is

$$
\gamma=s_{(1)}-s_{(2)}>0
$$

and $\|\widehat s-s\|_\infty<\gamma/2$, the winning candidate cannot change.

**Proof.** Any teacher winner can lose at most epsilon, while a competing score can gain at most epsilon. Their ordering is preserved when 2 epsilon < gamma. ∎

This is a sufficient condition on **final candidate scores**. The implementation does not prove such a bound from local MLP reconstruction errors. Downstream transformations can amplify perturbations, and examples with small teacher margins can change predictions under small score errors. The SVD proxy and ratio local-error threshold therefore provide evidence for selection, not a guarantee of final accuracy or improvements over pure quantization.

## 10. Accelerated execution

### 10.1 Mechanism

During each likelihood evaluation, `accelerated(...)` temporarily replaces eligible modules and restores the reference modules in a `finally` block.

| Representation | Accelerated path |
| --- | --- |
| Split BF16/INT4 MLP | Concatenated Gate/Up GEMM per branch, fused SwiGLU, packed INT4 kernels for quantized matrices |
| Pure INT4 MLP | Packed W4 tile dequantization and GEMM |
| Pure INT8 MLP | Signed INT8 groupwise dequantization and GEMM |
| SVD projection | Row-packed factor GEMM at 4/8/16 bits; direct transposed-left-factor support |
| Original BF16 MLP | PyTorch dense GEMM |

Packed codes and scales are loaded by tile and reconstructed inside the GEMM, avoiding a full dequantized matrix allocation for each packed projection call. These are Triton kernels, not a separate C implementation. Weight tiles are converted to activation precision for dot products, accumulated in FP32, and written in activation precision. They are not native INT4×INT4 arithmetic kernels, and activations are not quantized to INT4.

The current fixed tile configuration uses M = 16, N = 32 and K = 64 tile extents. The split adapter supports SiLU-like activations and bias-free Gate/Up branches. Its fused activation intentionally preserves activation-dtype rounding after SiLU and after multiplication. Final branch addition is separate.

### 10.2 Equivalence argument and its limit

A packed code q with scale s reconstructs the same logical reference weight sq. Applying the same indices, padding masks, scale groups and transpose mapping yields the same real-arithmetic matrix product. Concatenating Gate and Up weights is algebraically equivalent to computing the two projections separately and concatenating their outputs.

Floating-point reduction order, tiling and activation evaluation can differ, so these arguments do not establish bitwise equality. The executable checks use tolerances. Per-evaluation adapter counts record whether the expected accelerated representation was actually substituted.

### 10.3 Why acceleration remains an empirical claim

Fusion reduces some kernel launches and intermediate memory traffic. However, full-rank SVD adds factor GEMMs, narrow branches can reduce occupancy, fixed tiles can waste work, and first-use compilation adds overhead. Some workloads can therefore be slower despite lower storage.

The adapters also have different temporary-storage behavior. W4 adapters clone packed buffers; split adapters concatenate Gate/Up tensors and retain reference modules for restoration. SVD and INT8 adapters can share registered source buffers. Model tensor storage and process peak allocation must therefore be reported separately.

## 11. Accuracy, latency and memory use the same compressed model

```mermaid
flowchart TD
    A[Load frozen checkpoint] --> B[Training-side calibration and allocation]
    B --> C[Construct compressed representation]
    C --> D[Temporarily install accel adapters]
    D --> E[Run GISP likelihood requests once]
    E --> F[Record elapsed time and CUDA peaks]
    E --> G[Compute accuracy from the same returned likelihoods]
    F --> H[Write metrics and comparisons]
    G --> H
```

There is no independent recompression for latency followed by another recompression for accuracy.

- Baselines: convert once for the task job, then perform one official evaluation.
- Ratio: evaluate candidate configurations on training-side search/verification data, then evaluate the complete official split after the last layer is converted. Intermediate ratio rounds do not run the official split in `final_eval_only` mode.
- SVD: evaluate the original dense model and the complete-model SVD stages at 16, 8 and 4 bits. Each stage's score and resource measurements come from that stage's same likelihood call. Source factors are reused to construct successive stages.

The final predictions and primary metrics correspond to the final representation. The SVD history records stage accuracy and representation counts; the current stage-history rows do not retain every resource field for every intermediate stage, even though the evaluator computes them. Final resource fields are retained in the final metrics. Ratio search/verification logs also contain measurements, but they are not used as official comparison results.

## 12. Exact resource-measurement semantics

### 12.1 Timing boundary

The evaluator builds task requests and initializes HFLM before starting the timer. It installs accel adapters before timing. It then synchronizes CUDA, resets peak counters, starts `time.perf_counter`, calls `HFLM.loglikelihood`, and synchronizes before stopping the timer.

Included: likelihood tokenization/batching work inside HFLM, model forwards, log-probability processing inside that call, applicable device transfers, and first-use kernel compilation if a kernel is not already cached.

Excluded: checkpoint loading, SVD/planning/selection, initial task-request construction outside HFLM, adapter construction, and the subsequent Python `process_results`/metric aggregation loop. Consequently, this is likelihood-loop wall time rather than total job time, generation latency, time to first token, or pure GPU-kernel latency.

$$
\text{ms/example}=1000\,T/N,\qquad
\text{examples/second}=N/T.
$$

An example can generate several candidate requests, so milliseconds per example is not milliseconds per candidate or per generated token. The configured batch size describes HFLM request batching, not necessarily that many original multiple-choice examples.

### 12.2 Memory fields

| Field | Meaning |
| --- | --- |
| `model_tensor_bytes` | Registered reference model storage at the recorded representation, deduplicating shared underlying storage |
| `registered_model_tensor_bytes` | Same reference-storage concept recorded directly by the evaluator when available |
| `accelerated_model_tensor_bytes` | Registered storage reachable from the model while accelerated adapters are installed |
| `cuda_allocated_before_evaluation_bytes` | Process-local PyTorch allocated bytes after adapters are installed, before the likelihood call |
| `evaluation_extra_peak_cuda_bytes` | Peak allocated bytes minus that pre-evaluation allocated baseline |
| `peak_cuda_allocated_bytes` | Process-local PyTorch maximum allocated bytes during the measured likelihood interval |
| `peak_cuda_reserved_bytes` | Process-local PyTorch maximum allocator-reserved bytes during that interval |

`tensor_bytes` counts physical registered tensor storage, including unchanged model sections and persistent scales. It does not count every live tensor, external references, Python objects, host RAM, or all CUDA context/library allocations. GPU peak allocation can include retained calibration/SVD tensors and the original modules held for adapter restoration. Resetting peak counters does not release those tensors or clear the allocator cache. Reserved memory can also reflect prior calibration history.

These are different quantities; neither registered tensor size nor an experiment's CUDA peak should be described as an interchangeable deployment-memory requirement. Host-resident full SVD factors can consume substantial RAM and are outside these GPU fields.

### 12.3 Comparisons against pure quantization

For each compressed method, the resource table looks up BF16, INT8 and INT4 baselines with the same model, dataset and run. Resource differences are filled only when request SHA-256, sample count and evaluation batch size match.

$$
\Delta T=T_{\mathrm{method}}-T_{\mathrm{baseline}},\qquad
\Delta T_\%=100(T_{\mathrm{method}}/T_{\mathrm{baseline}}-1).
$$

Memory differences use the same formulas for the selected byte quantity. Positive values mean higher cost. Accuracy differences are in percentage points. The current exporter reports accuracy differences even when its resource match flag is false; that flag must still be checked before interpreting the row as a controlled comparison.

Early baseline results that lack registered bytes can inherit an exact byte count from another dataset for the same model/baseline/run, because pure-quantization weight storage is dataset independent. Latency and evaluation peaks are never transferred across datasets.

All workers share GPUs with other experiment lanes. Matching requests and batching does not match GPU contention, thermal state, compilation-cache state or allocator history. Current timing supports shared-GPU observations, not an isolated causal speedup claim. A controlled speed study would require fixed warmup, repeated measurements and equivalent device conditions.

## 13. Experimental matrix, defaults and execution

The configured model set is:

- `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-14B`.
- `meta-llama/Llama-3.1-8B-Instruct`.
- `meta-llama/Llama-2-7b-hf`.
- `mistralai/Mistral-7B-v0.3`.

Six models × eight datasets × (five ratios + three SVD methods + three baselines) gives **528 configured jobs**, not 528 completed or successful jobs. SVD jobs contain multiple official evaluations.

Weights are reused from `/workspace/P78123011/cache` with local-only checkpoint loading. Canonical task datasets are cached under `/workspace/P78123011/cache/gisp_datasets`; auxiliary harness dependencies are under `/workspace/P78123011/cache/gisp_eval_deps`.

Direct execution examples, from the project root, are:

```bash
CUDA_VISIBLE_DEVICES=1 /dataspace/P78123011/miniconda3/envs/py31014/bin/python \
  run_stripv13.py --model Qwen/Qwen3-4B --task arcc \
  --method ratio --ratio 0.3 --run v13_example --batch 4

CUDA_VISIBLE_DEVICES=0 /dataspace/P78123011/miniconda3/envs/py31014/bin/python \
  run_stripv13.py --model meta-llama/Llama-2-7b-hf --task hellaswag \
  --method sensitivity --run v13_example --batch 4
```

The CLI default batch size is 1; the queue requests 4. `--no-accel` selects the reference execution path for evaluation. Such runs should use distinct identifiers when comparing kernels, because a run name alone does not protect against manually overwriting a job directory.

The launcher defines three model lanes on GPU0 and two Qwen ratio lanes on GPU1. It staggers model loading using a lock and checks available GPU memory. Jobs are ordered with baselines before ratios, followed by SVD methods. Completion checks require V13/run/protocol metadata; they are not a cryptographic verification that current source files equal the files that produced a prior result. Failed jobs are recorded in `failures.json` and do not become completed results.

### 13.1 Confirmed queue argument-index defect

At the time of this documentation audit, `worker.py` constructs a command ending in `--ratio <value>` for ratio jobs, then assigns the retry batch size to `command[-1]`. For ratio commands, that position is the ratio argument, not the batch argument. A worker started from this source can therefore request an invalid ratio such as 4 instead of changing its batch size.

This is a launcher defect, not part of the allocation algorithm. Existing long-lived workers may have loaded an earlier source version; inspect their actual logged commands and failures rather than inferring their behavior from the current file alone. The direct entry-point examples above avoid this queue-specific issue. Correcting it requires targeting the value following `--batch`, then validating the resulting argument vector. This document does not establish that every already-running worker contains a corrected launcher.

## 14. Output structure and interpretation

```text
outputs/stripv13/{model}/{dataset}/{method}/{run}/
  run_config.json
  metrics.json
  predictions.jsonl
  # ratio details:
  allocation_metrics.json
  global_int4_allocation.json
  adaptive_allocation.json
  curve_points.json
  round_details.json
  layer_XX/
  # SVD details:
  allocation.csv
  component_scores.csv
  stage_precision_counts.csv
  predictions_stage_16.jsonl
  predictions_stage_8.jsonl
  predictions_stage_4.jsonl

logs/stripv13/{model}/{dataset}/{method}/{run}/
  run_config.json
  logging_stripv13.log
  metrics.json
  # SVD stage figures/tables, when produced

logs/launches/stripv13/{run}/
  manifest.json
  {lane}.log
  {lane}/
  source_snapshot/
  source_hashes.json

logs/summaries/stripv13/
  ratio_comparison/{run}/
    accuracy_comparison.csv
    accuracy_comparison.png
    {model}/accuracy_comparison.csv
    {model}/accuracy_comparison.png
  method_comparison/{run}/{model}/
    accuracy_comparison.csv
    accuracy_comparison.png
  resources_by_dataset_run/{run}/
    resources_by_dataset_run.csv
    vs_pure_quantization.csv
    {model}/
      resources_by_dataset_run.csv
      latency_comparison.png
      model_memory_comparison.png
      memory_comparison.png
```

Ratio method directory names are `ratio_0.1`, `ratio_0.3`, and so on. Each normal worker job produces a fresh compressed representation in memory. Model checkpoints are not saved. The `source_snapshot` directory is a provenance record captured for the run, not proof that changing files later changes code already loaded by a worker.

Top-level `metrics.json` is normalized by the V13 wrapper. Some nested records inherit V11/V12 field names and version strings from reused runtimes. Interpret them as implementation lineage, not a second independent experimental run. `predictions.jsonl` records candidate indices, references and raw/normalized likelihood lists; these are numerical candidate indices, not necessarily the original dataset's answer-label strings.

Accuracy figures preserve the existing annotated heatmap style. Resource figures are bar charts. Pending cells are blank; no legacy answer-letter scores are filled into V13 comparisons. Figures update after jobs finish. A nonempty chart or CSV does not establish completeness of the 528-job matrix.

## 15. Evidence and validation boundaries

| Check | What it establishes | What it does not establish |
| --- | --- | --- |
| [GISP parity check](../tests/check_stripv13_gisp.py) | For two examples per task on the same deterministic tiny random LM, V13 `acc`/`acc_norm` agree with GISP's evaluator | Full-dataset parity, every model shape, task-template correctness, or valid SIQA semantics |
| [Allocation integration check](../tests/check_stripv13_allocation.py) | A small model completes the ratio and three SVD allocation/evaluation paths | Real-model quality or throughput |
| [Existing accel checks](../accel/check.py) | W4 and split-MLP outputs agree with reference within test tolerances on checked shapes | Universal bitwise equality or end-to-end speedup |
| [Component accel checks](../tests/check_stripv13_accel.py) | Checked 4/8/16-bit factors, transposed factors, padded widths, mixed projection and INT8 baseline match reference within tolerances | All ranks, all long-sequence workloads, or every hardware configuration |
| Runtime assertions | Budget conservation, permitted precision transitions, complete evaluated sample counts and finite selected logits, where checked | Generalization guarantees or absence of every implementation defect |

Existing validation logs are under `logs/launches/stripv13/`: `gisp_parity_check.log`, `allocation_check.log`, `accel_check.log`, and `component_check.log`. The SIQA defect demonstrates why internal parity tests require an independent semantic audit of actual input sequences.

No theorem in this document proves that the ratio method outperforms uniform INT4, that the semantic heuristic is superior to activation energy, that equal-thirds allocation is optimal, or that accelerated execution is always faster. Those are experimental questions.

## 16. Assumption and guarantee register

| Statement | Status | Reason or required evidence |
| --- | --- | --- |
| Matched Gate/Up rows and Down columns form an exact two-branch decomposition before quantization | Proven in exact arithmetic | Proposition 1 |
| Ratio allocation preserves its feasible rounded global channel target | Algorithm invariant | Proposition 2 and runtime assertions |
| Full source SVD reconstructs its projection | Proven in exact arithmetic | Proposition 3 |
| Sensitivity formula equals an individual component's reconstructed-output MSE | Proven for the defined source/dequantized vectors | Proposition 4 |
| Progressive precision is nested and ends with equal global counts | Algorithm invariant | Proposition 5 |
| Each greedy step minimizes its current additive incremental surrogate | Conditional optimum | Exchange argument |
| The two-step allocation is jointly globally optimal | False in general | Explicit counterexample in Section 6.7 |
| Format association identifies safely compressible computation | Empirical hypothesis | Needs matched controls and held-out task evaluation |
| Non-format energy measures semantic importance | Empirical proxy | No semantic or causal identification proof |
| Small per-component error guarantees small total model error | Not established | Cross terms and downstream amplification |
| Small local reconstruction error guarantees accuracy | Not established | Only a final-score margin condition is sufficient |
| Packed weights always reduce end-to-end latency | Not established | Depends on workload, kernels, factorization and hardware |
| Current evaluator matches local GISP task processing | Reuse by construction, with limited parity evidence | Same task methods and HFLM path |
| Every inherited task template is semantically correct | False for the confirmed SIQA case | Literal-placeholder reproduction |
| Accuracy and resource metrics refer to the same compressed representation | Execution property | Single likelihood call per measured representation |

## 17. Implemented attention pruning coupled to the compressed MLP

Sources: [stripv13_attention.py](../methods/stripv13/stripv13_attention.py), [accel/group_dot.py](../accel/group_dot.py), and [accel/benchmark_attention.py](../accel/benchmark_attention.py).

### 17.1 Structural unit and exact masking equivalence

For GQA, remove a complete KV group together with every query head sharing it. Physically select retained Q/K/V projection rows and the matching O projection columns. Retain the original head dimension, RoPE coordinates, Q/K head normalization and query-to-KV sharing ratio. The supported forward implementations infer the remaining head counts from projection output shapes.

For a group g, let H_g denote its concatenated attention-head output before the O projection, and let O_g denote the corresponding O columns. Its residual-stream contribution is

$$
c_g=H_g O_g^T.
$$

Attention output is the sum of these contributions, plus its output bias when present. Removing groups S gives

$$
A_{\mathrm{pruned}}=A-\sum_{g\in S}c_g.
$$

This is an exact real-arithmetic identity because each retained head's softmax is independent of the deleted heads, its retained Q/K/V projections are unchanged, and O is linear. Preserving head dimension preserves attention scaling and rotary coordinates. Floating-point GEMM ordering can still differ. Physical removal reduces dense projection dimensions; zeroing contributions alone would not do so.

The structural tests compare physical pruning with explicit zeroing of the same head contributions for Qwen3, LLaMA GQA/MHA and Mistral, including a DynamicCache decode step. SDPA inference is exercised. Static cache allocation and checkpoint serialization with heterogeneous per-layer head counts are not supported by these tests; the original shared model config does not describe every pruned layer's new head count.

### 17.2 A shared output-space basis with MLP compression

First construct the mixed-precision MLP. Collect guide positions through that model, recording the attention input to O and the residual state u immediately before the MLP's post-attention normalization N.

Use the INT4 MLP branch's actual outputs at format positions to learn an output-space basis. Compute an SVD of those output vectors and retain enough directions to cover 80% of their squared singular energy, capped at 16 directions. Let P_F be the resulting orthogonal projector. If no supported format signal exists, use a rank-zero projector. For a generic MLP without the split branch, the code falls back to the current whole-MLP outputs.

This makes the attention score depend explicitly on the existing MLP representation. It is a format-associated MLP output subspace, not a proven semantic/nonsemantic decomposition.

For each candidate attention-group removal, compute

$$
y=u+M(N(u)),
\qquad
\widehat y_g=(u-c_g)+M(N(u-c_g)),
\qquad
\delta_g=\widehat y_g-y.
$$

The candidate risk is

$$
R_g=
\frac{
\mathbb E_w\|\delta_g\|^2
+\lambda\mathbb E_w\|\delta_g-\delta_gP_F\|^2
}{\mathbb E_w\|y\|^2+\epsilon},
\qquad\lambda=1.
$$

The first term measures deletion error after the already-compressed MLP. The second adds protection to errors outside that MLP's format-associated output directions. Thus the criterion shares the MLP method's contribution/subspace rationale and also accounts for the actual nonlinear MLP response.

### 17.3 Global allocation and limitations

Rank all candidate groups across layers by R_g. Delete the globally lowest-risk groups until the rounded target count is reached, subject to retaining at least one KV group and deleting at most half of the groups in any layer. The fraction is global, not a fixed per-layer fraction. The current pilot removes 72 of 288 KV groups: exactly 25% for the 36-layer Qwen3-4B model.

This is one-pass independent-group scoring through the MLP-compressed reference. It does not recollect later-layer inputs after each earlier attention deletion or globally optimize joint removal interactions. The implementation records combined per-layer deletion error after selecting all removals, but does not enforce an accuracy threshold on that quantity. A low-risk guide score is not a proof of preserved held-out accuracy.

The attention guide collector uses at most eight positions per example and defaults to 64 positions per layer, so it can stop before consuming all 16 available guide examples. Detailed selection scores go to `npz_artifacts/stripv13_attention/`; the layer counts, physical shapes and joint local errors remain in the readable `attention_pruning.json` result.

### 17.4 Production entry point

Attention pruning is opt-in and currently requires `--method ratio`:

```bash
CUDA_VISIBLE_DEVICES=0 /dataspace/P78123011/miniconda3/envs/py31014/bin/python \
  run_stripv13.py --model Qwen/Qwen3-4B --task arcc \
  --method ratio --ratio 0.5 --attention-prune-fraction 0.25 \
  --w4-backend group_dot_fused_add --run v13_attention_example --batch 4
```

The original ratio calibration/search/verification runs first. Immediately before the final official likelihood evaluation, a one-time callback calibrates and physically prunes attention. Accuracy and resource measurements then use that same attention-pruned model. Directory names include the pruning fraction and backend to separate these results from the default ratio experiment. `--attention-prune-fraction 0` retains the prior behavior.

The MLP candidate acceptance loop does not validate the subsequently pruned attention on the search/verification subsets. It remains necessary to inspect the final task scores before claiming an accuracy benefit.

## 18. Two W4A16 computation orders and fused output addition

The old `tile_dequant` kernel reconstructs BF16 weight tiles before the dot product:

$$
Y_{mn}=\sum_k X_{mk}\operatorname{BF16}(s_{n,g(k)}q_{nk}).
$$

The new `group_dot` kernel unpacks the same stored INT4 codes, performs each 64-value group's dot product with the unscaled codes, and applies that group's FP32 scale afterward:

$$
\widetilde Y_{mn}
=\sum_g s_{ng}\left(\sum_{k\in g}X_{mk}q_{nk}\right).
$$

Activations remain BF16 and the unpacked integer codes are converted to BF16 for Tensor Core dot products, with FP32 accumulation. This is not a native integer-activation INT4 dot-product implementation. Moving scales outside each group is valid in real arithmetic; using one scale for the whole reduction is invalid when groups have different scales.

The two implementations are not bitwise equivalent: `tile_dequant` rounds each scaled weight to BF16 before multiplication, whereas `group_dot` applies scales to FP32 partial dot products. The latter therefore approximates the unrounded dequantized matrix more directly, but can change full-model logits. Accuracy equivalence must be evaluated rather than inferred from distributivity.

`group_dot_fused_add` additionally computes the BF16 branch first and adds its result inside the INT4 Down GEMM's output store. It preserves the BF16 rounding of the INT4 branch output before adding the BF16 residual branch. This removes the separate branch-add kernel and one intermediate INT4-branch output write/read. It does not move the MLP nonlinearity outside its branch or merge the branches before SwiGLU.

Supported backend values are `tile_dequant`, `group_dot`, and `group_dot_fused_add`. The grouped-dot implementation currently requires 64-value quantization groups and applies to ratio split MLPs and pure INT4 baselines, not SVD-factor or INT8 kernels.

## 19. GPU0 attention/latency pilot

The measured pilot is `v13_attention25_mlp50_groupdot_20261217_225530`. It tests Qwen3-4B with a global 50% MLP INT4-channel allocation and optional global 25% attention-group removal. Both computation paths use the exact same pilot weights, quantized codes, scales, input tensors and pruning configuration.

For a quick calibration, the pilot uses the V11 scoring functions with seeded randomized rank-32 SVD and one original-model guide pass, followed by clip-1.0 conversion. It does not perform the production ratio method's full-SVD search/verification loop. Historical V13 channel-membership artifacts were not available for reconstruction. Consequently, this is a new latency pilot representation, not the old run's compressed model or an accuracy comparison with that run. Production `run_stripv13.py` keeps the full ratio allocator.

Measurement uses CUDA events, three warmup forwards and nine measured forwards, reporting the median. Kernel compilation is warmed outside the measured interval. Only the identified existing GPU0 experiment processes are temporarily stopped, then resumed in a `finally` block. GPU1 experiments continue. Input sequences are deterministic repetitions of tokenized training guide inputs; these are controlled shape workloads, not full-test examples.

The workloads are batch/sequence shapes (1,128), (1,512) and (4,128), with `use_cache=False` and `logits_to_keep=1`. This measures model prefill forward including the last-token LM head. It is not cached token decode or the earlier full-GISP likelihood-loop timing; the two timing datasets must not be mixed.

Measured results for the same attention-pruned model are:

| Batch × sequence | Tile dequant | Group dot | Group dot + fused add | Speedup: tile / fused |
| --- | ---: | ---: | ---: | ---: |
| 1 × 128 | 89.028 ms | 37.133 ms | 37.095 ms | 2.40× |
| 1 × 512 | 312.939 ms | 116.765 ms | 116.697 ms | 2.68× |
| 4 × 128 | 312.369 ms | 116.208 ms | 116.147 ms | 2.69× |

Attention pruning itself reduces these forward timings by approximately 0.3–1.2%, depending on workload and backend. Most observed speedup comes from the changed W4 GEMM computation order. The additional fused add gives a much smaller improvement than group-dot scaling alone.

Relative to `tile_dequant` on the same pruned model, group-dot last-token logits have relative L2 differences of approximately 1.3–2.2% in these three workloads. The measured last-token argmax agrees for these inputs, which is not evidence of equal full-dataset accuracy. Numerical differences and all individual timing samples are retained.

Results are under:

```text
logs/summaries/stripv13/attention_latency/v13_attention25_mlp50_groupdot_20261217_225530/
  run_config.json
  benchmark.json
  latency_comparison.csv
  latency_comparison.png
  memory_comparison.png
  attention_pruning.json
  attention_heads_by_layer.csv
  attention_heads_by_layer.png
```

The numerical/structure tests are `tests/check_group_dot.py` and `tests/check_stripv13_attention.py`. The tmux pilot wrapper is `cmd/stripv13_reasoning/benchmark_attention_gpu0.py`; it preserves PID start times before pause/resume to avoid signaling a reused PID. Pilot MLP channel memberships and detailed attention scores are stored under `npz_artifacts/stripv13_attention/{run}/`.

[Revision index](revision_index.md) · [Previous](ver13.2.md)

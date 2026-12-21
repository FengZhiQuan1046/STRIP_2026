# STRIPv15.4: Target-Conditioned Soft Bounds for Adaptive MLP Quantization

## 1. Status and objective

This is a new V15.4 specification for target-conditioned soft lower and upper bounds on per-layer low-bit neuron fractions. The allocator is implemented and has passed focused synthetic-model checks; pretrained accuracy results remain pending. The default backbone is `Qwen/Qwen3-4B`; the primary precision is 1-bit, with 2-bit as a controlled variant.

Use the task/DEU neuron scores and normalization defined below. Add one target-dependent soft-bound penalty to adaptive allocation. Derive the preferred range from the requested whole-model storage saving and the actual quantization format. The ranges change with that target; they are not fixed constants shared across compression levels. All layers participate in one model-wide allocation objective, so their final counts may differ.

Keep the whole-model byte budget fixed while redistributing quantization among layers. The hard budget controls total compression; the soft bounds discourage concentrating too much or too little quantization in one layer. Within a chosen layer count, select the lowest-scoring neurons. Reconstruct each student from the original BF16 checkpoint using the current dataset's scores.

The analytic reference allocation introduced below defines budget and bounds. It uses only original model dimensions and storage tables; it does not read a previous version's checkpoint, memberships, or official accuracy. Its reference count is not a mandatory final quota.

## 2. Deployment scope and neuron definition

Only the precision of MLP Gate, Up, and Down weights may change. Keep Attention weights, embeddings, LM head, normalization weights, residual dimensions, and activations in their original BF16 execution form. Preserve native runtime-buffer values and dtypes, including the original FP32 RoPE frequency buffer. All original MLP intermediate neurons remain represented. A selected neuron means the coupled Gate row, Up row, and Down column use low-bit storage; it does not mean that its activation or weight is set to zero.

For layer $\ell$, define the original gated MLP as follows:

$$
z_{\ell j}(h)=\operatorname{SiLU}((G_\ell h)_j)(U_\ell h)_j,\qquad M_\ell(h)=D_\ell z_\ell(h).
$$

- $\ell$: Decoder-layer index.
- $j$: Original MLP intermediate-neuron index.
- $h\in\mathbb R^{d_\ell}$: Normalized MLP input for one token.
- $d_\ell$: MLP input/output hidden width.
- $m_\ell$: Original intermediate width.
- $G_\ell,U_\ell\in\mathbb R^{m_\ell\times d_\ell}$: Gate and Up weight matrices.
- $D_\ell\in\mathbb R^{d_\ell\times m_\ell}$: Down weight matrix.
- $z_{\ell j}(h)$: Scalar gated activation of neuron $j$.
- $z_\ell(h)$: Vector containing all intermediate activations.
- $M_\ell(h)$: Original MLP output vector.
- $\operatorname{SiLU}$: Original Gate activation function.

The main path requires bias-free Qwen3 projections. Reject unsupported biased architectures rather than silently dropping their biases.

Partition each layer into low-bit neurons $Q_\ell$ and BF16 neurons $C_\ell$. Deploy:

$$
\widehat M_\ell(h)=D_{\ell,C_\ell}[\operatorname{SiLU}(G_{\ell,C_\ell}h)\odot U_{\ell,C_\ell}h]+\widehat D_{\ell,Q_\ell}[\operatorname{SiLU}(\widehat G_{\ell,Q_\ell}h)\odot\widehat U_{\ell,Q_\ell}h].
$$

- $Q_\ell,C_\ell$: Disjoint channel sets whose union is every original intermediate neuron.
- Subscripts $C_\ell$ or $Q_\ell$: Select Gate/Up rows and matching Down columns.
- Hats: Packed weights reconstructed at execution precision.
- $\odot$: Elementwise multiplication.
- $\widehat M_\ell$: Executable mixed-precision MLP.

Sort channel indices before assembling each branch. Both branches receive the same input and return the original hidden width; add their outputs. Do not deploy SVD factors or retain a full BF16 copy of the low-bit branch.

## 3. Calibration questions and data roles

Run independent dataset-conditioned experiments for ARC Challenge, ARC Easy, BoolQ, HellaSwag, OpenBookQA, PIQA, SIQA, and Winogrande. Use seed 0 and at most 64,000 calibration input tokens per dataset, counting all answer options. Use the official task's zero-shot context and exact context/continuation tokenization. Limit each option sequence to 512 tokens using the established answer-preserving encoding rule.

Select complete training questions with a seeded permutation. Assign three of every four questions to the fit role and the remaining question to the selection pool. For fewer than four selected questions, reserve a complete final question for selection and require a nonempty fit set. Never divide a question's options across roles. Use the first complete selection groups fitting a 64-option-sequence cap for all candidate KL comparisons; report the actual question and option counts. Unused selection-pool questions do not become fit data.

| Role | Permitted use |
| --- | --- |
| Fit | Activations, task gradients, DEU relevance, global scores, local proposal screening |
| Selection | Original-teacher choice KL, budget-feasible candidate choice, cross-layer exchanges |
| Official evaluation | Final target-task and transfer metrics only |

Record original training indices, option ordering, gold indices, token/label tensor hashes, request hashes, task-YAML hashes, split hashes, actual tokens, and model revision. For matched comparisons, use the same sampled questions as the existing dataset-conditioned campaigns when their manifests match.

## 4. Define one common task objective for all layers

For complete question $x$ and answer option $c$, define continuation loglikelihood and the original teacher's choice posterior:

$$
v_T(c\mid x)=\sum_{t\in\mathcal T_{x,c}^{\mathrm{ans}}}\log P_T(s_{x,c,t}\mid s_{x,c,<t}),\qquad p_T(c\mid x)=\frac{\exp v_T(c\mid x)}{\sum_{c'\in\mathcal C(x)}\exp v_T(c'\mid x)}.
$$

Use a negative gold-versus-alternatives margin as the default differentiable task loss:

$$
\mathcal L_{\mathrm{task}}(x)=\log\sum_{c\in\mathcal C(x)\setminus\{c^*(x)\}}\exp v_T(c\mid x)-v_T(c^*(x)\mid x).
$$

Compute its gradient at every original-teacher MLP output:

$$
\gamma_{\ell,c,t}(x)=\frac{\partial\mathcal L_{\mathrm{task}}(x)}{\partial y_{\ell,c,t}(x)}.
$$

- $x$: A complete calibration question, including its context and all options.
- $\mathcal C(x)$: Its actual option-index set; do not assume exactly four choices.
- $c,c'$: Option indices.
- $c^*(x)$: Gold option index from training labels.
- $s_{x,c,t}$: Token at sequence position $t$ when option $c$ is appended to the question context.
- $s_{x,c,<t}$: Tokens preceding that position.
- $\mathcal T_{x,c}^{\mathrm{ans}}$: Supervised continuation-token positions.
- $P_T$: Original BF16 teacher's next-token distribution.
- $v_T$: Sum of answer-token log probabilities, without answer-length normalization.
- $p_T$: Teacher posterior across complete answer options.
- $y_{\ell,c,t}=D_\ell z_{\ell,c,t}$: Layer-$\ell$ Down output for the option sequence at position $t$.
- $\gamma_{\ell,c,t}$: Gradient vector in that output space.

All layers use this same full-question objective and question weights. Freeze every model parameter; backward computes activation gradients only. Do not use the gradient of teacher-versus-identical-teacher KL for initialization, because that gradient vanishes at equality. Teacher KL is instead measured on actual perturbed students during selection.

## 5. Sample matched activation/gradient positions across all layers

For each fit question and option, uniformly sample without replacement up to eight visible token positions that can affect continuation likelihood. Exclude only positions with no possible causal contribution, such as the final sequence output after all supervised predictions. Sample from the eligible context and continuation-prediction positions, not only the final answer token. Seed sampling deterministically from the run seed, question index, and option index, and use exactly the same positions at every layer.

If an option has $T_{x,c}$ eligible positions, sample $n_{x,c}=\min(8,T_{x,c})$ positions into $\mathcal P_{x,c}$. Store normalized MLP inputs, original gated activations or sufficient reconstruction statistics, original outputs, and gradients at these positions. The task loss still includes every supervised answer token and every option; sampling limits stored feature positions.

- $T_{x,c}$: Number of eligible positions in option sequence $(x,c)$.
- $n_{x,c}$: Number of sampled positions.
- $\mathcal P_{x,c}$: Their index set.

The expansion factor $T_{x,c}/n_{x,c}$ below approximates a full token sum from sampled positions. Squaring a sampled estimate introduces sampling variability; do not claim that the resulting squared score is an unbiased estimate. Report sampling rules and repeat a denser-position control before a final scientific claim.

Original-teacher SVD factors and option likelihoods may be reused only after validating model, questions, tensors, and extraction definitions. Existing one-position gradient or relevance caches cannot be treated as equivalent to this eight-position protocol. Recompute incompatible gradients and DEU statistics.

## 6. Compute dataset-aware DEU relevance

For each original Down matrix, construct a truncated SVD analysis:

$$
D_\ell\approx\sum_{i=1}^{r_\ell}\sigma_{\ell i}u_{\ell i}v_{\ell i}^{T}.
$$

Use $r_\ell=\min(128,d_\ell,m_\ell)$, randomized oversampling of up to 16 directions, two power iterations, FP32 arithmetic, and seed 0. Save the actual retained rank and relative Frobenius reconstruction residual. The decomposition is analysis-only and does not truncate deployed weights.

Estimate relevance on fit questions:

$$
a_{\ell i}=\frac{1}{n_F}\sum_{x\in\mathcal D_F}\frac{1}{|\mathcal C(x)|}\sum_{c\in\mathcal C(x)}\frac{1}{n_{x,c}}\sum_{t\in\mathcal P_{x,c}}\left|\sigma_{\ell i}(v_{\ell i}^{T}z_{\ell,c,t})(u_{\ell i}^{T}\gamma_{\ell,c,t})\right|.
$$

- $\mathcal D_F$: Fit-question set; $n_F=|\mathcal D_F|$.
- $i$: DEU index within a layer.
- $r_\ell$: Retained analysis rank.
- $\sigma_{\ell i}$: Singular value, or DEU gain.
- $u_{\ell i}\in\mathbb R^{d_\ell}$: Unit left singular vector, or output effector direction.
- $v_{\ell i}\in\mathbb R^{m_\ell}$: Unit right singular vector, or detector direction.
- $z_{\ell,c,t}$: Original intermediate activation vector at the sampled position.
- $a_{\ell i}$: Nonnegative dataset-conditioned contribution magnitude.
- $|\cdot|$: Scalar absolute value, or set cardinality when applied to a set.

Take absolute contributions before averaging so opposing signs do not cancel. Keep the raw relevance scale across layers. Do not normalize each layer's DEU relevance vector to unit sum; that would discard information about relative layer contribution.

## 7. Measure each neuron's low-bit perturbation

For the selected experiment bit depth $b\in\{1,2\}$, build the quantized Gate/Up activation and a Down-vector reference:

$$
\widehat z_{\ell j}(h)=\operatorname{SiLU}((\widehat G_\ell h)_j)(\widehat U_\ell h)_j,\qquad\delta y_{\ell j}(h)=D_\ell[:,j]z_{\ell j}(h)-\widehat D_\ell[:,j]\widehat z_{\ell j}(h).
$$

- $b$: Low-bit weight depth, 1 by default and 2 for the matched control.
- $D_\ell[:,j]$: Original Down column associated with neuron $j$.
- $\delta y_{\ell j}$: Original-minus-quantized contribution error vector.
- Hats: Weights quantized and reconstructed with the experiment's exact format.

For ranking, use full original neuron order when grouping the reference Down matrix. This yields one fixed proposal score per neuron before membership is known. Final selected-column packing changes Down groups and scales; ranking proxies are not exact assembled-candidate errors. Rebuild and evaluate real packed branches after selection.

## 8. Assign two nonnegative scores to every neuron

### 8.1 Task-perturbation score

Aggregate a neuron's first-order task effect over positions and complete options before squaring:

$$
\Delta_{\ell j}(x)=\sum_{c\in\mathcal C(x)}\frac{T_{x,c}}{n_{x,c}}\sum_{t\in\mathcal P_{x,c}}\gamma_{\ell,c,t}(x)^T\delta y_{\ell j,c,t}(x),\qquad S_{\ell j}^{\mathrm{task}}=\frac{1}{n_F}\sum_{x\in\mathcal D_F}\Delta_{\ell j}(x)^2.
$$

- $\delta y_{\ell j,c,t}(x)$: Neuron perturbation evaluated at the recorded option/token input.
- $\Delta_{\ell j}(x)$: Sampled first-order loss-perturbation estimate, up to the original-minus-quantized sign convention.
- $S_{\ell j}^{\mathrm{task}}$: Mean squared task-perturbation score.

Squaring makes the sign convention immaterial. This is a sensitivity proxy, not actual loss or an exact KL approximation. Do not divide gradients by their own norms: their magnitudes help compare effects across layers in the common task-loss space.

### 8.2 DEU-weighted perturbation score

Measure whether the quantization error lies in important DEU output directions:

$$
S_{\ell j}^{\mathrm{DEU}}=\frac{1}{n_F}\sum_{x\in\mathcal D_F}\frac{1}{|\mathcal C(x)|}\sum_{c\in\mathcal C(x)}\frac{1}{n_{x,c}}\sum_{t\in\mathcal P_{x,c}}\sum_{i=1}^{r_\ell}a_{\ell i}\left(u_{\ell i}^{T}\delta y_{\ell j,c,t}(x)\right)^2.
$$

- $S_{\ell j}^{\mathrm{DEU}}$: Quantization perturbation energy weighted by dataset-relevant DEUs.
- $u_{\ell i}^{T}\delta y$: Error projected onto one DEU effector direction.

A high DEU relevance alone does not make a neuron unsafe to quantize. Its actual quantization error must also overlap that direction. A DEU index is not a neuron index; the projection maps subspace information onto each executable neuron action.

### 8.3 Memory-bounded evaluation of the scores

Do not materialize a tensor containing a hidden-width perturbation vector for every sample and every neuron. Contract the original and quantized Down vectors first:

$$
\gamma^T\delta y_{\ell j}=z_{\ell j}(\gamma^TD_\ell[:,j])-\widehat z_{\ell j}(\gamma^T\widehat D_\ell[:,j]),\qquad u_{\ell i}^T\delta y_{\ell j}=z_{\ell j}(u_{\ell i}^TD_\ell[:,j])-\widehat z_{\ell j}(u_{\ell i}^T\widehat D_\ell[:,j]).
$$

Here $\gamma$ abbreviates the matched $\gamma_{\ell,c,t}(x)$ for the current sample; all other symbols retain their definitions. These identities are exact for the fixed ranking-proxy grouping. Stream feature chunks through one layer's original/quantized matrices at a time, accumulate complete-question task effects before squaring, and write raw per-neuron scores to disk. The task gradient already includes the complete-option loss coefficients; do not multiply those coefficients a second time. Only the final score arrays and rank identities need to be present together for layer-mean normalization, global normalization, and sorting. Jointly considering all layers does not require storing every layer's activation tensor on GPU simultaneously.

## 9. Normalize within each layer, then rank all layers together

### 9.1 Additional layer-mean normalization

Let the global neuron set be $\mathcal I=\{(\ell,j):0\le\ell<L,\ 0\le j<m_\ell\}$. For each layer and each raw score family, compute its mean across all original intermediate neurons and divide by that mean:

$$
\mu_\ell^q=\frac{1}{m_\ell}\sum_{j=0}^{m_\ell-1}S_{\ell j}^q,\qquad R_{\ell j}^q=\frac{S_{\ell j}^q}{\max(\mu_\ell^q,\epsilon)},\qquad q\in\{\mathrm{task},\mathrm{DEU}\}.
$$

- $L$: Number of decoder layers.
- $\mathcal I$: Every original intermediate-neuron identity across the model.
- $\ell,j$: Layer index and original intermediate-neuron index.
- $m_\ell$: Number of original intermediate neurons in layer $\ell$.
- $q$: Score-family label, either task or DEU; it is not a bit depth.
- $S_{\ell j}^{\mathrm{task}}$: Raw task-perturbation score defined in Section 8.1.
- $S_{\ell j}^{\mathrm{DEU}}$: Raw DEU-weighted perturbation score defined in Section 8.2.
- $\mu_\ell^q$: Mean raw score for that layer and score family.
- $R_{\ell j}^q$: Additional layer-mean-normalized score.
- $\epsilon=10^{-30}$: Numerical denominator floor.
- $\max$: Selects the larger argument to avoid a zero denominator.

The normalization population is all $m_\ell$ neurons, including neurons with zero raw score. Compute raw and normalized scores once per dataset and bit depth from the original teacher. Reuse these scores across targets, but recompute each target's budget, reference fraction, soft bounds, and allocation. Keep raw DEU relevance $a_{\ell i}$ unchanged; the new normalization acts on the completed neuron scores, after both raw score families have been computed.

An all-zero layer/family remains an all-zero normalized array. Record every mean and every zero or denominator-floor case. Reject negative or nonfinite raw scores rather than hide them through normalization. Use FP64 reductions and division.

### 9.2 Retain the existing global family balancing

Apply the existing whole-model family normalization to the new arrays, then combine the families:

$$
Z_q=\sum_{(a,j')\in\mathcal I}R_{a j'}^q,\qquad\widetilde S_{\ell j}^q=\frac{R_{\ell j}^q}{\max(Z_q,\epsilon)},\qquad S_{\ell j}=\widetilde S_{\ell j}^{\mathrm{task}}+\lambda\widetilde S_{\ell j}^{\mathrm{DEU}},\qquad\lambda=1.
$$

- $a,j'$: Dummy layer/neuron indices spanning the global sum.
- $Z_q$: Global denominator of score family $q$, computed after layer-mean normalization.
- $\widetilde S_{\ell j}^q$: Globally normalized score of one family.
- $S_{\ell j}$ without a family superscript: Final combined ranking score.
- $\lambda$: DEU weight, fixed to 1 before official evaluation.
- $\epsilon$: The same numerical floor as above.

If one entire family is zero, its contribution remains zero and the other family supplies the ranking; log this fallback. If both families are zero, stop and report an unusable calibration signal.

### 9.3 Ranking within the adaptive allocator

Sort each layer's neurons by increasing combined score, then ascending fit-side contribution-output MSE, then original channel index. The fit-side tie breaker remains the mean squared norm of the individual contribution perturbation. Keep a complete model-wide sorted score list for auditing as well.

At a fixed per-layer count, use that layer's lowest-score neurons. Across layers, compare score changes together with the soft-bound penalty from Section 12. Selection is therefore based on a count-dependent marginal objective rather than an unrestricted prefix of one immutable global list. A low raw score alone cannot bypass the layer's increasing over-compression penalty.

## 10. Exact deployed storage

### Quantization formats

Use input-axis groups of $g=64$ weights and one FP32 scale per group. Pad the last input group with zeros. For 1-bit weights, use the mean absolute padded-group weight as scale and reconstruct as negative or positive scale, with zero assigned the positive sign. Pack eight sign codes per byte. For 2-bit weights, use maximum absolute weight divided by three as scale, four levels $\{-3,-1,+1,+3\}$ times scale, and thresholds at negative twice scale, zero, and positive twice scale. Pack four codes per byte. All-zero groups reconstruct to zero.

The stored bytes per group are:

$$
q_b=gb/8+4.
$$

- $g$: Input group size, 64.
- $q_b$: Packed code bytes plus FP32 scale bytes for a group at bit depth $b$.

### Per-layer storage table

For $k$ selected neurons in a bias-free layer, include INT32 selected-index buffers:

$$
B_{\ell,b}(k)=6d_\ell(m_\ell-k)+2k\left\lceil d_\ell/g\right\rceil q_b+d_\ell\left\lceil k/g\right\rceil q_b+4k.
$$

- $k$: Number of selected low-bit neurons in that layer, from zero through $m_\ell$.
- $B_{\ell,b}(k)$: Actual mixed-precision MLP tensor bytes.
- First term: Original BF16 Gate/Up/Down slices for unselected neurons.
- Second term: Packed Gate and Up rows and their scales/padding.
- Third term: Packed selected-column Down matrix and its scales/padding.
- Final term: Four-byte original channel indices.
- $\lceil\cdot\rceil$: Integer ceiling.

Check this table against actual module storage at group boundaries. Preserve original channel order within each branch. Do not assume saved bytes increase monotonically at every channel increment: adding a Down group can temporarily increase storage.

### Model-wide storage

$$
B(Q)=B_{\mathrm{fixed}}+\sum_{\ell=0}^{L-1}B_{\ell,b}(k_\ell),\qquad k_\ell=|Q_\ell|,\qquad q_\ell=k_\ell/m_\ell.
$$

- $Q_\ell$: Original neuron indices assigned to low-bit storage in layer $\ell$.
- $Q$: All layer memberships together.
- $k_\ell$: Selected low-bit neuron count.
- $q_\ell$: Selected low-bit fraction of that layer's MLP neurons.
- $B_{\mathrm{fixed}}$: Original non-MLP registered bytes, deduplicating tied tensors.
- $B(Q)$: Actual registered model bytes, including packed codes, scales, padding, BF16 slices, and selected-index buffers.

Requested whole-model storage savings are $\rho\in\{0.20,0.30,0.40,0.50\}$. These are not the MLP neuron fractions. Use the existing serialization reserve and maximum oversaving tolerance:

$$
T_\rho=\lfloor(1-\rho)B_0\rfloor-H,\qquad H=\min(1048576,\lfloor0.001B_0\rfloor),\qquad \rho\le1-B(Q)/B_0\le\rho+\tau,\qquad \tau=0.005.
$$

- $\rho$: Requested fraction of original whole-model storage to save.
- $B_0$: Fresh original model's registered bytes.
- $T_\rho$: Maximum deployed registered bytes after reserving checkpoint-header space.
- $H$: Header reserve in bytes; it is inside the stated saving tolerance.
- $\tau$: Existing maximum oversaving fraction, 0.005 of original bytes.
- $\lfloor\cdot\rfloor$: Integer floor.

## 11. Derive soft bounds from the global target

### 11.1 Convert the byte target into a reference MLP fraction

The default Qwen3-4B has 36 equal-width MLPs, each with hidden width 2,560 and intermediate width 9,728. For every common integer count $k$, evaluate the model bytes if every layer selected that count:

$$
B_{\mathrm{unif},b}(k)=B_{\mathrm{fixed}}+\sum_{\ell=0}^{L-1}B_{\ell,b}(k),\qquad \mathcal K_\rho=\{k\in\{0,\ldots,m\}:B_{\mathrm{unif},b}(k)\le T_\rho,\ \rho\le1-B_{\mathrm{unif},b}(k)/B_0\le\rho+\tau\}.
$$

Choose the feasible reference with the greatest deployed bytes, meaning the closest represented saving to the requested target under the header reserve:

$$
k_\rho\in\operatorname*{arg\,max}_{k\in\mathcal K_\rho}B_{\mathrm{unif},b}(k),\qquad c_\rho=k_\rho/m,\qquad B_\rho=B_{\mathrm{unif},b}(k_\rho).
$$

- $m$: Common original MLP intermediate width, 9,728.
- $B_{\mathrm{unif},b}(k)$: Analytic uniform-reference whole-model bytes at bit depth $b$.
- $\mathcal K_\rho$: Common counts satisfying the requested byte target and tolerance.
- $k_\rho$: Reference count; choose the smaller count if deployed-byte values tie.
- $c_\rho$: Reference MLP low-bit fraction implied by the requested whole-model target and quantization format.
- $B_\rho$: Fixed deployed-byte budget used by every adaptive allocation for this target.
- $\operatorname*{arg\,max}$: Feasible argument maximizing the indicated byte total.

Scan every common count. Padding makes bytes nonmonotonic, so binary search is not valid. If the reference set is empty, report an unsupported reference-budget case; this is not proof that every possible nonuniform assignment is infeasible. The primary reference rule assumes the equal MLP dimensions of Qwen3-4B; a different architecture needs a separately specified reference construction.

The reference uses no data-dependent memberships. For an initial feasible solver state, each layer can select its own lowest-score $k_\rho$ neurons from the current dataset. Global optimization then redistributes counts. This is an analytic solver seed, not a reused V15.1 student.

### 11.2 Target-conditioned preferred lower and upper fractions

Use one predeclared band-width parameter $\alpha=0.25$:

$$
w_\rho=\max\left(\alpha\min(c_\rho,1-c_\rho),1/m\right),\qquad \ell_\rho=\max(0,c_\rho-w_\rho),\qquad u_\rho=\min(1,c_\rho+w_\rho).
$$

- $\alpha$: Relative band-width coefficient, fixed at 0.25 for the primary method.
- $w_\rho$: Band half-width in neuron-fraction units; the one-neuron floor handles discretization near endpoints.
- $\ell_\rho$: Preferred lower low-bit fraction in every layer for this target.
- $u_\rho$: Preferred upper low-bit fraction in every layer for this target.
- $c_\rho$: Reference fraction computed from the requested byte target.

The same target-dependent band applies to equal-width layers, but the selected counts within it need not be equal. At low saving targets, the upper preference discourages excessive concentration. At high targets, the band moves upward with the required MLP quantization fraction. Its width narrows as either the selected or remaining-BF16 fraction approaches zero. Bit depth changes the reference conversion and therefore changes the bounds as well.

### 11.3 Illustrative 1-bit Qwen3-4B bounds

The following values use original registered bytes 8,044,936,448; 36 MLPs of width 9,728; hidden width 2,560; group size 64; FP32 scales; INT32 memberships; and the header reserve above. They are storage calculations, not measured accuracy results.

| Requested whole-model saving | Reference low-bit count per layer | Reference MLP fraction | Soft lower fraction | Soft upper fraction | Fixed actual whole-model saving |
| --- | --- | --- | --- | --- | --- |
| 20% | 3,216 | 33.0592% | 24.7944% | 41.3240% | 20.016434% |
| 30% | 4,822 | 49.5683% | 37.1762% | 61.9603% | 30.018640% |
| 40% | 6,427 | 66.0670% | 57.5838% | 74.5503% | 40.014404% |
| 50% | 8,033 | 82.5761% | 78.2201% | 86.9321% | 50.016610% |

For example, a 0.20 whole-model target implies about 0.3306 of MLP neurons in the reference 1-bit branch. The preferred layer range is therefore about 0.2479 to 0.4132, rather than a band centered directly on 0.20. At a 0.50 whole-model target, the center rises to about 0.8258, so the preferred range rises to about 0.7822 to 0.8693. A constant layer cap across all requested targets would not express this dependency.

## 12. Add a soft penalty and optimize adaptive counts

### 12.1 Penalize deviations without assigning a fixed quota

Define a squared-hinge penalty outside the preferred band:

$$
P_\rho(Q)=\sum_{\ell=0}^{L-1}\frac{m_\ell}{M}\left[\left(\frac{[\ell_\rho-q_\ell]_+}{w_\rho}\right)^2+\left(\frac{[q_\ell-u_\rho]_+}{w_\rho}\right)^2\right],\qquad M=\sum_{\ell=0}^{L-1}m_\ell,\qquad [x]_+=\max(x,0).
$$

- $P_\rho$: Model-wide soft-bound violation penalty at the requested target.
- $M$: Total original MLP neuron count; 350,208 for Qwen3-4B.
- $m_\ell/M$: Layer weight, equal to $1/36$ for the default backbone.
- $q_\ell$: Actual selected-neuron fraction in layer $\ell$.
- $[x]_+$: Positive-part function.
- The first squared term penalizes falling below the preferred lower fraction.
- The second squared term penalizes exceeding the preferred upper fraction.
- Dividing by $w_\rho$ measures violations relative to this target's band width.

Inside the band, the penalty is zero and neuron scores determine redistribution. Outside it, the marginal penalty grows with the deviation. These are soft preferences, not a claim that every final layer must lie inside the band. Report actual violations. Do not call a hard clamp a soft-bound implementation.

### 12.2 Global score objective with a hard total budget

Let $C_\ell(k)$ be the sum of that layer's $k$ lowest combined neuron scores. Optimize:

$$
F_\rho(Q)=\sum_{\ell=0}^{L-1}C_\ell(k_\ell)+\eta P_\rho(Q),\qquad C_\ell(k)=\sum_{j\in Q_\ell(k)}S_{\ell j},\qquad \eta=1,\qquad B(Q)=B_\rho.
$$

- $Q_\ell(k)$: Lowest-score $k$ original neurons in the layer under the fixed deterministic order.
- $C_\ell(k)$: Prefix sum of those scores, with $C_\ell(0)=0$.
- $S_{\ell j}$: Combined task/DEU score from Section 9.
- $F_\rho$: Allocation objective combining neuron risk and target-conditioned soft preferences.
- $\eta$: Soft-penalty strength, fixed to 1 before official evaluation.
- $B(Q)=B_\rho$: Hard equality fixing the model-wide registered bytes throughout redistribution.

Because the total bytes are fixed, a soft-bound penalty cannot improve its objective by changing the requested total compression. Bounds affect which layers carry quantization. The actual saving is always $1-B_\rho/B_0$, reported beside the requested $\rho$. Exact decimal targets may not be representable by integer packed bytes and checkpoint headers; the reference conversion resolves that granularity once, before score optimization. Do not use the wider tolerance to change the total saving during search.

### 12.3 Practical count solver

1. Compute all layer prefix-score sums, exact byte tables, the target reference, and its soft band. Create a fresh byte-feasible seed with count $k_\rho$ in every layer and lowest-score identities from the current dataset. Its penalty is zero.
2. Consider every ordered pair of distinct layers. Restore the highest-score 64 currently selected neurons in one layer and quantize the next lowest-score 64 unselected neurons in the other. Require enough selected/unselected neurons.
3. Compute the exact pair's change in prefix-score sums and soft penalty. Retain only candidates whose actual table bytes remain exactly $B_\rho$. For equal Qwen3 MLP dimensions, paired 64-neuron transfers preserve group-count byte changes; still check tables explicitly.
4. Globally choose the candidate with the greatest decrease in $F_\rho$, breaking exact ties by restoration layer and addition layer. Accept only a decrease above $10^{-12}$ in the FP64 objective. Recompute marginal penalties from the updated counts after every acceptance.
5. Stop when no improving candidate exists in this neighborhood or after 64 accepted transfers. This is bounded coordinate search, not a claim of globally optimal allocation. Counts can differ in multiples of 64 while their total storage remains fixed.
6. Build the real packed student from the resulting memberships. Check its registered bytes equal $B_\rho$ and save pre/post-solver counts, memberships, objective, penalty, and convergence reason.

A candidate's marginal cost includes the change in its layer penalty. A layer near or above its upper preference becomes less attractive for additional quantization; restoring neurons from a layer below its lower preference becomes more expensive. The solver does not force unequal counts when the scores do not support a beneficial redistribution.

## 13. Keep the same soft bounds active during teacher-KL repair

Measure complete-student original-teacher choice KL on the fixed held-out selection questions:

$$
\mathcal J(Q)=\frac{1}{|\mathcal D_S|}\sum_{x\in\mathcal D_S}\sum_{c\in\mathcal C(x)}p_T(c\mid x)\log\frac{p_T(c\mid x)}{p_Q(c\mid x)}.
$$

- $\mathcal D_S$: Selection questions disjoint from fit.
- $p_T$: Original teacher's complete-option posterior defined in Section 4.
- $p_Q$: Actual assembled student's posterior from the same complete continuation likelihoods.
- $\mathcal J$: Mean option-posterior KL in nats; it is not official accuracy.

Keep the V15.3 bounded proposal protocol: fit-side packed-MLP errors propose up to six restoration layers and up to six addition layers; restore the highest-score selected neurons and add the lowest-score unselected neurons. Use 64-neuron paired transfers and retain exact-budget pairs. Screen proposals on the same current-prefix fit inputs and evaluate up to eight finalists with full-student selection KL. Use at most two rounds and four accepted exchanges per round. Recompute current-prefix measurements after every acceptance. No candidate-coverage modification or source-checkpoint initialization is part of this version.

Apply the same soft-bound preference to candidate acceptance:

$$
R_\rho(Q)=\frac{\mathcal J(Q)}{\max(\mathcal J(Q_{\mathrm{init}}),10^{-6})}+\eta P_\rho(Q).
$$

- $Q_{\mathrm{init}}$: Packed assignment after the score-based count solver, before KL repair.
- $R_\rho$: Dimensionless regularized selection objective.
- The denominator uses a fixed initial-KL scale in nats for all candidates in that target run.
- $\eta$: The same fixed soft-penalty strength as in the count solver.

Accept a candidate only if all conditions hold: registered bytes equal $B_\rho$; all measurements are finite; raw KL decreases by more than $10^{-6}$ nats; and $R_\rho$ decreases by more than $10^{-9}$. Choose the smallest $R_\rho$, then raw KL, local fit error, and deterministic pair identity. A candidate may cross a soft boundary if its KL improvement compensates the penalty, but it cannot bypass the fixed total-byte budget or worsen raw selection KL.

Record the raw KL, penalty, regularized objective, proposed membership, budget result, acceptance decision, and stop reason. If the bounded search finds no acceptable pair, retain the score-solver result. This does not prove no better allocation exists. Gradients/rankings remain fixed original-teacher statistics; no optimizer, ridge refitting, residual correction, or precision change beyond the selected low-bit weights is added.

## 14. Validation, evaluation, and artifacts

Verify raw-score formulas and matched sample positions; score normalization and deterministic ties; exact code/scale/padding/index storage; and every analytic-reference feasibility calculation. Check that changing the requested total target changes its reference and preferred bounds. Test zero penalty inside the band, positive quadratic penalties outside it, and count-dependent marginal costs. Verify each accepted transfer preserves exact bytes, that count-solver objective decreases, and that accepted KL repairs decrease both raw KL and the regularized objective.

Measure actual packed MLP relative output error on fit inputs; retain the 0.05 diagnostic threshold and report every failure without relabeling it. Soft-bound compliance and output quality are separate diagnostics. Preserve all non-MLP tensors and native runtime-buffer dtypes, including FP32 RoPE frequency buffers. Check saved-and-reloaded outputs, bytes, and KL against their pre-save values. Serialized checkpoint saving must satisfy the requested target and 0.005 maximum oversaving tolerance; the fixed header reserve covers format overhead.

Save original data manifests, source fingerprints, teacher likelihoods/gradients, SVD factors/residuals, raw/normalized scores, per-layer orders and prefix sums, exact byte tables, the reference scan, preferred bounds, the penalty coefficient and acceptance thresholds, every transfer, solver-seed/post-solver/final memberships, counts, penalties, actual bytes, quality flags, and all repair decisions. Store the single penalty coefficient eta once; initialization and repair use the same coefficient.

Evaluate ARC-C, ARC-E, BoolQ, HellaSwag, OBQA, PIQA, SIQA, and Winogrande independently at requested whole-model savings 0.2/0.3/0.4/0.5. Evaluate each target dataset first, then the other seven for transfer. Use official zero-shot complete-continuation likelihood evaluation. Retain raw `acc` and every available `acc_norm` separately. Official evaluation does not choose bands, eta, solver transfers, or KL candidates.

Compare with V15.3 at matched targets and report actual bytes. A penalty-zero control must use the same fixed-byte count solver with eta zero, rather than silently switching initialization/search, to isolate the soft-bound treatment. Calibration-seed repeats and changes to alpha/eta are separate declared controls.

Generate allocation plots only for ARC-C, using one main panel with final low-bit count bars, recorded-initialization overlays where useful, and the percentage axis. Soft lower/upper guide lines may be drawn in the same panel. Do not add a lower initial-allocation/difference panel. Store English figures and tables under `logs/summaries/`, large numeric arrays under `npz_artifacts/`, packed checkpoints/predictions under `outputs/`, and dynamically updated English score reports under `docs/reports/`.

## 15. Default configuration and project placement

| Setting | Primary value |
| --- | --- |
| Backbone | Qwen/Qwen3-4B |
| Primary low-bit depth | 1 bit |
| Controlled low-bit depth | 2 bits, with its own target-to-neuron conversion |
| Requested whole-model storage savings | 0.20, 0.30, 0.40, 0.50 |
| Calibration budget / seed | 64,000 tokens per dataset / 0 |
| Sequence length / sampled fit positions | At most 512 / up to 8 shared across layers |
| Selection option cap | 64, keeping questions complete |
| Down SVD rank / oversampling / power iterations | 128 / up to 16 / 2 |
| Raw task/DEU scores and normalization | As defined in Sections 4-9; lambda 1 |
| Band center | Exact target-derived analytic reference fraction |
| Band half-width | max(0.25 times min(center, 1-center), one-neuron fraction) |
| Soft penalty | Layer-weighted normalized squared hinges |
| Penalty strength eta | 1 in both allocation and KL repair |
| Global budget during redistribution | Fixed registered bytes B_rho |
| Score-solver transfer size / accepted-transfer cap | 64 paired neurons / 64 |
| KL rounds / accepted exchanges per round | 2 / at most 4 |
| Full-KL finalist cap per step | 8 |
| KL reduction / regularized-objective thresholds | 1e-6 nats / 1e-9 |
| Main-method weight fitting | None |
| Allocation figures | ARC-C only; single main panel |
| Experiment execution | tmux when explicitly launched |

The new allocator is implemented in `methods/stripv15_4/`, with the public entry at `run_stripv15_4.py` and launchers in `cmd/stripv15_4_reasoning/`, and focused checks in `tests/`. Reuse shared packed-weight kernels under `core/` and `accel/`. Use a distinct identity such as `mlp_target_softbounds_layermean_int1_fixedbytes_kl_v1`; record bit depth, alpha, eta, exact target bytes, and target semantics in each artifact.

## 16. Scope and limits

Soft bounds discourage concentrated quantization but do not mathematically guarantee a strict per-layer cap or improved official accuracy. Report every lower/upper violation and its penalty. Preferred ranges are target-derived and layer counts remain data-adaptive; the overall byte budget is hard and unchanged by the penalty.

The analytic reference and 64-neuron search neighborhood assume the equal-width default backbone and may limit attainable count patterns. Raw perturbation scores remain approximations, Down grouping changes with selected identities, and bounded local/KL searches can miss better assignments. Large whole-model saving targets can still require binarizing most MLP neurons even with balanced allocation. A finite byte-feasible solution can fail quality diagnostics. No accuracy gain is claimed until new experiments complete.

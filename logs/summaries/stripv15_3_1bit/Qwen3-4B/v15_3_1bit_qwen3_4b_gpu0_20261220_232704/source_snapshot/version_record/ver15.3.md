# STRIPv15.3: Layer-Mean Score Normalization for Global MLP Precision Allocation

## 1. Status and objective

This document is a complete proposed specification. Creating this record does not implement the method or launch an experiment. Its default backbone is `Qwen/Qwen3-4B`. The primary experiment uses a 1-bit MLP branch; a 2-bit branch is a controlled variant. Each dataset and storage target produces its own static student checkpoint.

The only algorithmic change from V15.2 is an additional layer-mean normalization of each raw neuron-score family before the existing global normalization and ranking. Task/DEU raw-score definitions, calibration data, sampled positions, quantization, byte budgets, global-prefix initialization, and bounded KL exchanges retain the same protocol. This record spells out the complete method below.

The normalization is applied separately to task-perturbation scores and DEU-weighted perturbation scores. It rescales each family by its own mean across neurons in the same layer. It uses fit-side statistics only and introduces no normalization hyperparameter search.

The objective is to allow different layers to receive different numbers of low-bit MLP neurons. Collect activation and task-gradient statistics across all layers, assign every intermediate neuron a comparable global score, and rank all neurons together. Preserve high-scoring neurons in BF16 and assign low-scoring neurons to the low-bit branch until the measured whole-model storage target is met. Then check the assembled student and refine its allocation using complete-model teacher KL.

The default does not prescribe the same neuron fraction per layer, allocate by layer tensor size alone, or impose a fixed minimum BF16 fraction in every layer. Layer counts are outcomes of global ranking and byte feasibility. Different neurons can receive different decisions even when their original weight magnitudes are similar.

## 2. Deployment scope and neuron definition

Only the precision of MLP Gate, Up, and Down weights may change. Keep Attention weights, embeddings, LM head, normalization weights, residual dimensions, and activations in their original BF16 execution form. Preserve native runtime-buffer values and dtypes, including the original FP32 RoPE frequency buffer. This is the verified checkpoint behavior used by the repaired V15.2 runner, not an additional precision change. All original MLP intermediate neurons remain represented. A selected neuron means the coupled Gate row, Up row, and Down column use low-bit storage; it does not mean that its activation or weight is set to zero.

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

The normalization population is all $m_\ell$ neurons, including neurons with zero raw score. Compute this once per dataset and bit depth from the original teacher, before selecting any storage target. Use the same normalized scores for all four targets. Keep raw DEU relevance $a_{\ell i}$ unchanged; the new normalization acts on the completed neuron scores, after both raw score families have been computed.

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

### 9.3 Global selection still allows different layer counts

Sort all neuron identities by increasing final $S_{\ell j}$. For exact ties, retain ascending fit-side contribution-output MSE, then layer index, then original channel index. The tie-breaker is the mean squared norm of $\delta y$ over the same fit samples; its definition is unchanged. Do not add another tie-break normalization or weighted objective.

For any nonzero layer/family whose mean exceeds the floor, the mean of $R_{\ell j}^q$ is 1. With Qwen3-4B's equal layer widths, this equalizes each such layer's total mass within that score family. Neuron-score distributions still differ, so the low-score global prefix can select different counts from different layers. For example, layer-normalized arrays `[0, 0, 3]` and `[1, 1, 1]` both have mean 1, but selecting the two globally lowest scores selects two neurons from the first layer and none from the second. This is an illustration of ranking, not a storage-budget example.

For Qwen3-4B, rank all $36\times9728=350208$ neurons together. Its low-score prefix is eligible for low-bit assignment and its high-score tail remains BF16. Actual packed storage determines the prefix length. No per-layer selection quota follows from mean normalization.

### 9.4 Intended effect and limitation

This additional normalization removes raw layer-mean scale differences within each score family when the denominator floor is inactive. Consequently, a large raw score mass in one layer does not by itself determine that layer's normalized mean. The method deliberately trades raw layer-mean sensitivity information for a common relative score scale. It does not guarantee an accurate allocation, remove within-layer outliers, or account for all joint quantization interactions. Measure the effect using a matched comparison; improved accuracy is a hypothesis.

The KL proposal screen, finalist selection, exchange block size, and acceptance rule remain as specified in Section 11. The normalization also changes the score ordering used to propose exchanges; that is a direct consequence of the same single score transformation, not a separate repair-policy change.

## 10. Convert the global ranking into exact whole-model bytes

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

### Global prefix selection

Let $\pi$ be the ascending global ranking, $Q(n)$ its first $n$ neuron identities, and $k_\ell(n)$ the number of those identities belonging to layer $\ell$. The exact model bytes for that prefix are:

$$
B(n)=B_{\mathrm{fixed}}+\sum_{\ell=0}^{L-1}B_{\ell,b}(k_\ell(n)).
$$

- $\pi$: Ordered global neuron list, including deterministic tie-breaks.
- $n$: Number of globally selected low-bit neurons.
- $Q(n)$: Selected global prefix; its layer subsets define $Q_\ell$.
- $k_\ell(n)$: Resulting layer-specific low-bit count.
- $B_{\mathrm{fixed}}$: Original non-MLP registered storage, deduplicating tied tensors.
- $B(n)$: Full deployed registered tensor storage.

For requested whole-model storage saving $\rho\in\{0.20,0.30,0.40,0.50\}$, enforce:

$$
B(n)\le\left\lfloor(1-\rho)B_0\right\rfloor-H,\qquad \rho\le1-B(n)/B_0\le\rho+\tau.
$$

- $\rho$: Requested saving relative to original full-model bytes; it is not a neuron fraction.
- $B_0$: Fresh original BF16 registered model bytes.
- $H=\min(1048576,\lfloor0.001B_0\rfloor)$: Header reserve, in bytes, inside the total tolerance.
- $\tau=0.005$: Maximum allowed oversaving fraction.
- $\lfloor\cdot\rfloor$: Integer floor.

Scan all global prefixes using precomputed layer tables and running counts. Choose the smallest feasible $n$ as initialization. This preserves the global low-risk ordering while meeting exact bytes. If no prefix is feasible, report a ranking-prefix feasibility failure; do not describe this as proof that every possible non-prefix allocation is infeasible.

The induced low-bit neuron fraction is $n/|\mathcal I|$. If the user describes protecting the high-score top-$X$ fraction, its induced value is $X=1-n/|\mathcal I|$. A fixed independent $X$ and fixed whole-model byte saving generally cannot both be imposed. The primary experiment chooses bytes first and reports the resulting $X$ and all $k_\ell$.

## 11. Evaluate the assembled student and repair allocation globally

Construct every layer from the original BF16 weights using the selected sets and real packed groups. The actual student posterior is $p_Q(c\mid x)$, obtained from full answer-continuation likelihoods with all selected layers active. Compare against the fixed original teacher:

$$
\mathcal J(Q)=\frac{1}{|\mathcal D_S|}\sum_{x\in\mathcal D_S}\sum_{c\in\mathcal C(x)}p_T(c\mid x)\log\frac{p_T(c\mid x)}{p_Q(c\mid x)}.
$$

- $Q$: Complete model-wide assignment of low-bit neurons.
- $\mathcal D_S$: Fixed selection-question set, disjoint from fit.
- $p_Q$: Assembled student's option posterior.
- $\mathcal J(Q)$: Measured full-student original-teacher choice KL.

The score sum used for initialization is not equal to this KL. Joint Gate/Up nonlinearities, packing changes, and propagation through other compressed layers require full-student evaluation.

Use the following bounded repair procedure by default:

1. Measure current packed MLP-output errors on fit questions. Propose restoration blocks from up to six layers with the largest fit-side error contributions, and addition blocks from up to six other layers offering the next lowest-score unselected neurons. These counts limit proposal cost, not final per-layer quotas.
2. Restore a block of 64 currently low-bit neurons to BF16 in one layer, prioritizing the highest-score selected neurons there. In another layer, quantize its next lowest-score BF16 neurons. Search nearby addition counts around the required byte match; try up to 64 extra channels around the estimated count. Repack every changed Down branch from original weights.
3. Measure actual bytes. Discard any exchange outside the original global budget and tolerance. Restoration and addition need not have equal counts because packing costs can differ.
4. Screen proposals by actual current-prefix fit-side output perturbation. Evaluate up to eight finalists by full-student $\mathcal J$ on the same selection questions and cached teacher targets.
5. Accept only a finite candidate reducing $\mathcal J$ by more than $10^{-6}$ nats. Use local fit error, then deterministic identity order, only for ties. Commit both affected layers together.
6. A proposal round permits at most four accepted exchanges, regenerating proposals and current-student fit measurements after every acceptance. Perform at most two rounds, hence at most eight accepted exchanges overall. Stop early if no feasible improving proposal remains. Record unsuccessful proposals and stop reasons.

All proposals use the same current student as their baseline. Do not compare a local MLP error in one layer with a task KL in another as if they were the same quantity. Save the initial global-prefix assignment and the final repaired assignment separately. Repair can produce a final assignment that is not a strict prefix of the original score list; report this explicitly.

The primary method keeps original-teacher rankings fixed during these bounded exchanges and reevaluates actual candidate outputs. An additional full student-gradient/global-reranking pass is a separate controlled variant, not an implicit part of the method. No O/Down ridge correction, optimizer update, added residual module, or precision beyond the selected BF16/low-bit representation is included in the main experiment.

## 12. Quality checks, checkpoints, and reporting

Measure relative MLP-output error after packing on fit inputs, and absolute/incremental full-student teacher KL on selection questions. Use 0.05 as the initial MLP relative squared-error diagnostic threshold. A score above it is recorded as a quality failure, never relabeled a pass. This threshold does not force the same compression fraction or a fixed per-layer cap. If no byte-feasible quality-passing student is found, retain the best finite feasible measurement as a quality-failed result; do not silently lower the requested saving.

Count all codes, FP32 scales, input padding, BF16 slices, and registered INT32 memberships. Preserve tied tensor storage in CPU checkpoint export. Save memberships once as registered buffers, and reconstruct them from those buffers on load. After saving, check actual serialized bytes against the requested saving and the same 0.005 tolerance. A serialization miss is an explicit storage failure, not an instruction to change score rankings based on official test results.

For every dataset-target-bit combination, save:

- Calibration manifests, position selections, task definition hashes, model revision, and source fingerprints.
- Original-teacher option likelihoods, sampled gradients, SVD ranks/residuals, and raw DEU relevance.
- Raw task/DEU scores, layer means, zero/floor flags, layer-normalized arrays, post-normalization global denominators, combined scores, tie-break errors, and global rank identities.
- Exact layer storage tables and feasible-prefix scan results.
- Initial/final per-layer low-bit and BF16 neuron counts, memberships, byte contributions, score mass, and local error.
- Initial/final full-student KL, all repair proposals, accepted exchanges, and quality status.
- Full packed checkpoint, tensor bytes, serialized bytes, and exact reconstruction metadata.
- Official predictions, metrics, evaluation-request hashes, resource measurements, and errors.

Readable plots must include raw and normalized score distributions by layer, each layer's summed raw and normalized scores, initial/final low-bit neuron counts, per-layer low-bit fractions, selected score mass, and layer-output errors. Show initialization explicitly; do not reconstruct an unsaved initial count from final memberships. Keep large numeric arrays under `npz_artifacts/`.

## 13. Evaluation and required controls

Evaluate one completed student per dataset, bit depth, and whole-model saving target. Evaluate the target dataset first and then the seven other datasets to measure transfer. Use untouched official splits and the established zero-shot complete-answer likelihood protocol. Keep raw `acc` and every available `acc_norm` separately. For paper-aligned display, BoolQ and Winogrande use `acc`; PIQA, HellaSwag, ARC-E, ARC-C, and OBQA use `acc_norm`. SIQA is an explicit extra task using its native `acc`. Label seven-task and eight-task averages separately if both are reported.

The primary comparison is V15.2 versus V15.3 with matched dataset, original-teacher statistics, bit depth, storage target, calibration seed, and evaluation requests. Compute V15.3's layer means from the same raw arrays when their provenance is compatible. Recompute normalized scores, global ranks, initial memberships, assembled checkpoints, KL exchanges, and final evaluations. Existing V15.2 masks are not V15.3 masks.

Use fixed $\lambda=1$ and the same bounded search budget in both versions. Preserve V15.2's raw-MSE fit screen, candidate-layer limits, eight-finalist cap, 64-neuron restoration blocks, two rounds, and KL acceptance threshold. The sole algorithmic treatment is the normalization in Section 9; a V15.1 warm start, altered candidate coverage, alternate screening metric, or variable block size belongs to a separate version.

A single-seed result is exploratory. Use additional matched seeds before claiming robust improvement. Official test accuracy does not set normalization parameters or select candidate masks.

## 14. Complete execution order

1. Create a fresh dataset/target/bit run and fingerprint the original BF16 checkpoint and source.
2. Prepare complete training questions, disjoint fit/selection roles, and common sampled positions for all layers.
3. Compute original-teacher option distributions and full-question task gradients without updating parameters.
4. Decompose original Down matrices and measure raw dataset-aware DEU relevance.
5. Compute binary or INT2 perturbations and both raw scores for every original intermediate neuron.
6. Compute per-layer means for each score family; apply layer-mean normalization, retain whole-model family normalization, combine scores, and save the global ranking.
7. Build exact layer byte tables; scan global prefixes and select the initial feasible assignment.
8. Construct the real packed student and save its initial layerwise allocation and measured KL.
9. Perform bounded, byte-feasible cross-layer exchanges using fit proposals and selection KL.
10. Validate non-MLP identity, complete neuron coverage, bytes, serialized checkpoint, and reload equivalence.
11. Evaluate official target/transfer tasks and dynamically update the English report.

## 15. Default configuration and project placement

| Setting | Primary default |
| --- | --- |
| Backbone | `Qwen/Qwen3-4B` |
| Primary low-bit depth / controlled depth | 1 / 2 |
| Whole-model storage savings | 0.20, 0.30, 0.40, 0.50 |
| Calibration tokens per dataset / seed | 64,000 / 0 |
| Maximum option length | 512 tokens |
| Fit/selection split | Three of four complete questions / remaining questions |
| Selection probe cap | 64 complete-group option sequences |
| Sampled positions per fit option | Up to 8, matched across layers |
| Down analysis rank / oversampling / power iterations | 128 / up to 16 / 2 |
| Additional score normalization | Divide each raw score family by its own layer mean; FP64; floor $10^{-30}$ |
| Existing score-family balancing | Whole-model sums after layer-mean normalization; task and DEU kept separate |
| DEU weight | 1 |
| Quantization group / scale dtype | 64 input weights / FP32 |
| Activations and non-MLP weights | BF16 |
| Stored selected indices | INT32 |
| Maximum storage oversaving | 0.005 of original bytes |
| MLP output-error diagnostic threshold | 0.05 |
| Exchange block / proposal rounds / finalists | 64 neurons / 2 / up to 8 |
| Maximum accepted exchanges / minimum KL improvement | 8 / $10^{-6}$ nats |
| Main-method weight fitting or training | None |

Place new algorithm code under `methods/stripv15_3/`, the public entry at `run_stripv15_3.py`, and launchers under `cmd/stripv15_3_reasoning/`. Keep reusable packing kernels under `core/` and `accel/`, checks under `tests/`, readable summaries and figures under `logs/`, official predictions and checkpoints under `outputs/`, large statistics under `npz_artifacts/`, and dynamic English tables under `docs/reports/`. Run GPU experiments in tmux by default. Use distinct algorithm identities such as `mlp_global_deu_task_layermean_int1_kl_exchange_v1` and its INT2 counterpart. Record bit depth and target semantics in every checkpoint and report.

Before a pretrained claim, verify explicit-versus-vectorized score agreement, complete-question gradient coefficients, cross-layer position alignment, correct per-layer means followed by global family normalization, invariance to a positive per-layer/family score multiplier when the floor is inactive, zero-score fallbacks, deterministic global ties, legal neuron memberships, exact 1/2-bit storage at group boundaries, nonmonotonic-prefix scanning, unchanged non-MLP state, and checkpoint reload equivalence. A synthetic layer-sensitivity test should show that global selection can assign different counts to equal-size layers; do not force different counts when the measured scores do not justify them.

## 16. Scope and limits

The raw DEU interpretation, task objective, quantization perturbation proxy, byte accounting, and KL exchange procedure are defined in this document. The additional layer-mean score normalization is a proposed project-specific adaptation. It is not a measured improvement at the time this record is written.

The main limitations remain first-order task approximation, finite sampled positions, truncated DEU analysis, fixed original-teacher rankings, proxy-versus-selected Down-group differences, and limited exchange search. Mean normalization additionally removes raw differences in average layer sensitivity. Dense BF16/low-bit branch execution needs measured latency and memory; reduced stored bits alone do not establish faster inference. At aggressive storage targets, even an improved allocation can require binarizing most MLP neurons. Preserve explicit storage and quality failures instead of claiming that normalized scores guarantee recovery.

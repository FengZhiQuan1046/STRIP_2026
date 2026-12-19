# STRIPv15: MLP-only BF16/INT2 channel allocation

## Status and scope

This document specifies the V15 method. Its implementation passes small-model execution, storage-budget, and unchanged-Attention checks. The Qwen3-4B pretrained reasoning campaign has been launched; pending or incomplete scores are not V15 results. The `baseline2bit` and `baseline1bit` experiments quantize **all** MLP weights and are separate controls.

The default backbone is `Qwen/Qwen3-4B`. Start from a fresh frozen BF16 checkpoint for each target saving. Keep every Attention projection, head dimension, RoPE setting, normalization, embedding, and LM head at its original shape and BF16 precision. Only MLP Gate, Up, and Down weights may change precision. Do not delete MLP channels, prune Attention, refit Attention O, or quantize Attention weights.

V15 progressively assigns selected **intermediate channels** to packed INT2 while leaving the remaining channels in BF16. It proposes channels by measured quantization-output error, then selects actual packed candidates by original-teacher answer-distribution KL under a hard whole-model byte target. Its algorithm identifier is `mlp_channel_int2_teacher_kl_v1`; existing results retain their own identifiers.

## Precision representation

For each layer, partition its original intermediate channels into disjoint sets $Q$ and $C$, with $Q\cup C$ equal to the complete original channel set. Use the same membership in all three MLP projections:

| Projection | INT2 part | BF16 part |
| --- | --- | --- |
| Gate | Rows indexed by $Q$ | Rows indexed by $C$ |
| Up | Rows indexed by $Q$ | Rows indexed by $C$ |
| Down | Columns indexed by $Q$ | Columns indexed by $C$ |

The executable MLP is

$$
\widehat M(x)=D_C\bigl(\operatorname{SiLU}(G_Cx)\odot U_Cx\bigr)
+\mathcal D(Q_2(D_Q))\bigl(\operatorname{SiLU}(\mathcal D(Q_2(G_Q))x)\odot\mathcal D(Q_2(U_Q))x\bigr)+b_D.
$$

The BF16 branch uses original weight slices. The INT2 branch retains all selected channels but quantizes its Gate/Up rows and Down columns. Add the original Down bias once. No low-rank factor or full BF16 copy of the INT2 branch is deployed.

Use this exact 2-bit format: independent groups of 64 input weights, one FP32 scale per group, four signed reconstruction levels $\{-3,-1,+1,+3\}$, and four packed codes per byte. For each group, $s=\max|w|/3$; encode by thresholds $-2s$, $0$, and $2s$. A zero-scale group reconstructs as zero. Pad only the stored input axis to a complete group and exclude padded values from the linear result. For Down, form the selected-column matrix **before** quantization, so its groups, scales, and padding match the deployed narrow branch. Keep activation and output dtypes BF16. CUDA may use a fused packed INT2 GEMM; reference dequantization must reproduce its numerical behavior within normal BF16 tolerance.

## Whole-model storage target

Define original model storage $B_0$ from the fresh BF16 checkpoint and choose a requested whole-model saving $r$. The deployed target is $B_{\mathrm{target}}=\lfloor(1-r)B_0\rfloor$. The intended sweep is $r\in\{0.20,0.30,0.40,0.50\}$, subject to exact feasibility. Every candidate's storage count includes BF16 weights, packed INT2 bytes, FP32 scales, group padding, and any persisted membership or checkpoint metadata. Attention contributes **zero** saved bytes.

For layer $\ell$, calculate an exact saving table $S_\ell(k)$ for every legal selected-channel count $k$, using the actual packed representation after channel partitioning. Down padding can make successive counts have unequal savings; do not approximate every channel as saving the same number of bytes or assume the table is strictly monotonic. Its capacity is $C_\ell=\max_k S_\ell(k)$. Reject $r$ before compression if the required whole-model saving exceeds $\sum_\ell C_\ell$. Never compensate for an infeasible MLP-only target by changing Attention or silently lowering the target.

Allocate the remaining required bytes progressively across layers, weighted by editable MLP bytes and a training-only low-error quantization-capacity heuristic. Reserve exact maximum capacity in future layers so an early choice cannot make the final target unreachable. Storage is a hard feasibility constraint. It is not a divisor, reward, or penalty in candidate quality scores. Accept final storage only if it reaches the requested saving and does not exceed it by more than 0.005 of original model bytes.

For Qwen3-4B, registered-tensor byte accounting gives $B_0=8{,}044{,}936{,}448$ bytes. Quantizing **all** MLP channels with the specified INT2 format gives $3{,}506{,}240{,}768$ bytes, as measured in the full-MLP INT2 baseline: a 56.4168% whole-model reduction. A 50% whole-model target therefore needs approximately 88.6% of MLP channels in INT2. If each of the 36 layers uses the same channel count, the smallest count that reaches this target is **8,623 of 9,728 channels per layer (88.641%)**. Progressive layer allocation can use different counts, but must still meet the exact global byte target; this storage calculation predicts no accuracy.

## Channel proposals and progressive selection

Use **training-side** calibration from the eight multiple-choice reasoning tasks: ARC Challenge, ARC Easy, BoolQ, HellaSwag, OpenBookQA, PIQA, SIQA, and Winogrande. Keep every answer option of each selected question. Use seed 0 and a default total calibration budget of 512,000 tokens balanced across tasks. Split complete training questions into fit and selection sets; never divide one question's options. Record actual split membership, token counts, source task definitions, and request hashes. Official evaluation examples cannot influence channel ranking, candidate selection, or thresholds.

For each layer, capture the original layer on inputs from the already committed compressed prefix. Quantize Gate/Up/Down with the INT2 format to estimate each channel's contribution-output perturbation:

$$
e_j=\mathbb E_w\left[\left\|D_{:,j}z_j-\widehat D_{:,j}\widehat z_j\right\|_2^2\right],
\quad z_j=\operatorname{SiLU}((Gx)_j)(Ux)_j.
$$

Rank channels by **smallest measured $e_j$ first**. Do not use DEU importance, activation magnitude, or error per saved byte to rank them. This independent-channel score only proposes memberships: simultaneous quantization is nonlinear, and Down scales change when selected columns are packed together. Construct and measure every shortlisted candidate using its actual INT2 branch.

For each layer, consider feasible channel counts near its allocated byte need. The local budget allows at most one model-wide tolerance share of undersaving; a zero-INT2 candidate is considered only when that local allocation is zero. Reserve future-layer capacity, so the final layer can still meet the whole-model target. Pilot-screen candidates using local block-output error, then evaluate up to three finalists on the held-out training-side selection probes. **KL chooses among these finalists; it does not rank individual channels.**

For a complete training question $x$ and each answer option $c\in C(x)$, run the candidate current block, the unchanged remaining decoder, final norm, and LM head. Sum answer-token log probabilities to obtain continuation loglikelihood $\ell_a(c\mid x)$, then normalize across all options:

$$
p_a(c\mid x)=\frac{\exp(\ell_a(c\mid x))}{\sum_{d\in C(x)}\exp(\ell_a(d\mid x))}.
$$

The fixed target $p_T(c\mid x)$ comes from the **original complete BF16 teacher** on the same questions. Its mean choice-posterior KL for candidate $a$ is

$$
L(a)=\frac{1}{|\mathcal X|}\sum_{x\in\mathcal X}\sum_{c\in C(x)}
p_T(c\mid x)\log\frac{p_T(c\mid x)}{p_a(c\mid x)}.
$$

Compute $L(0)$ on the **same already-compressed prefix**, leaving the current MLP at original BF16 and using the same unchanged suffix. Rank byte-feasible finalists by incremental KL $R(a)=L(a)-L(0)$; use correct-answer margin drop and local block error only to break ties. A negative $R(a)$ can mean this action partly compensates earlier compression drift. Record $L(a)$, $L(0)$, $R(a)$, choice counts, selected channels, actual bytes, and all candidate outcomes. Only when complete option groups are unavailable, use KL over the full next-token distribution at the same prediction position and explicitly label that different comparison mode.

Measure the actual relative MLP-output error after packing as a separate quality diagnostic: squared candidate-minus-original output error divided by squared original output energy on the same inputs. Use an initial threshold of 0.05; record a failure if the chosen action exceeds it rather than relabeling the action as accepted. Report the whole-model budget and quality outcomes separately. Commit the selected MLP before capturing the next layer. The original Attention module must remain the same object with identical BF16 tensors throughout the search and in the final student.

## Evaluation and reporting

Evaluate one completed student per target on the official evaluation split of the same eight tasks, using zero-shot answer continuation likelihood. Retain each task's native `acc`/`acc_norm`, dataset split, request hash, and source YAML hash. Report actual whole-model bytes, MLP INT2/BF16 channel and weight counts by layer, quantization-output error, teacher KL, quality status, and warm inference latency/peak memory. Compare only runs with compatible dataset and scoring protocols. The full-MLP INT2 baseline is a useful control, but its scores do not establish V15 performance.

The implementation keeps algorithm code under `methods/stripv15/`, the public entry point at `run_stripv15.py`, the GPU launcher under `cmd/stripv15_reasoning/`, checks under `tests/`, readable summaries under `logs/`, predictions under `outputs/`, and large numeric memberships under `npz_artifacts/`. Each execution uses a new run identifier and source fingerprint; a V14 run cannot be resumed as V15. Run the GPU experiment in tmux by default.

## Required verification before a pretrained V15 claim

1. On a small Qwen3 model, verify all non-MLP state tensors remain bitwise identical and BF16, all original MLP channels remain represented, and the packed INT2 branch matches its reference computation.
2. Verify exact storage accounting across Down group boundaries and reject infeasible whole-model targets without modifying Attention.
3. Verify fit/selection question separation, original-teacher KL selection, source fingerprints, and full official evaluation outputs.
4. Run the requested Qwen3-4B targets; treat incomplete, stopped, or failed runs as missing results.


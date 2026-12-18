# v14.10: Direct output-error MLP proposals and teacher-KL decisions

## Identity and status

Current V14; implemented/tested, no new pretrained experiment launched by this change. Full specification copied below. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Rank MLP channels by the smallest measured quantization contribution-output error, removing DEU/format association and contribution-normalization factors from this ranking. Layer allocation also estimates low-error quantization capacity. Actual packed candidate MLPs are measured again because narrow Down grouping and channel interactions differ from the proposal. Retain DEU-guided attention proposals, attention protection, all-task GISP processing and common original-teacher response KL for final decisions. Storage remains a feasibility constraint only. Algorithm: hybrid_output_error_teacher_kl_v3. Keep the main version V14; this retrospective decimal number is documentation only.

## Evidence

- [logs/verification/stripv14/output_error_teacher_kl_v3_regression.log](../logs/verification/stripv14/output_error_teacher_kl_v3_regression.log)
- [logs/verification/stripv14/output_error_teacher_kl_v3_gisp_integration.log](../logs/verification/stripv14/output_error_teacher_kl_v3_gisp_integration.log)
- [stripv14/hybrid.py](../methods/stripv14/hybrid.py)
- [stripv14/hybrid_policy.py](../methods/stripv14/hybrid_policy.py)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

## Complete current specification

# STRIPv14: budget-matched DEU pruning and dimension-reduced attention

## 1. Objective and status

V14 compares models at **20%, 30%, 40%, and 50% savings in total deployed model weight storage relative to the original BF16 checkpoint**. The current default, `hybrid_qkvo_w4`, jointly allocates QK/VO structural pruning and channel-coupled MLP BF16/INT4 precision one complete layer at a time. The earlier `structural` method deletes MLP channels; `mixed_w4a16` quantizes attention rows. Both remain explicit alternatives. The current protected hybrid screens candidates by block-output reconstruction, then selects by the smallest incremental original-teacher response KL under the storage constraint. O maps the smaller attention output back to the original residual width. Source singular-component theory explains the detector/effector basis; a separate source-DEU deletion quota is no longer imposed.

The primary structural V14 path is implemented in [stripv14/](../methods/stripv14/README.md), with [run_stripv14.py](../run_stripv14.py) as its entry point. CPU/CUDA small-model integration checks validate its byte budgets, reduced forward, caches, serialization, and evaluation integration. Pretrained-model accuracy or speed improvements are not established by these functional checks. The existing V13 attention pilot physically deletes entire GQA head groups; V14 targets directions inside retained heads. Its result files are separate from V13. Optional control families below remain experimental specifications unless explicitly identified as implemented.

The earlier `structural` variant uses BF16 structural compression in both attention and MLPs. The current hybrid default uses dense BF16 structural attention and BF16/INT4 MLP channel branches. V13-style BF16/INT4 MLPs are a matched-storage control and an optional hybrid variant, identified separately. A reduced bit width and a physically reduced dimension are different operations even when their storage savings match.

### 1.1 Current default: DEU-projected structural units with action-specific risk

The current default remains named V14, using `--compression hybrid_qkvo_w4 --hybrid-attention-policy protected`. Its algorithm identifier is `hybrid_output_error_teacher_kl_v3`. Existing v1/v2 runs are not modified or reinterpreted. Revision v3 replaces the DEU-weighted MLP quantization proposal with measured output error; final action selection retains the common teacher KL objective. The implementation is in [deu_projection.py](../methods/stripv14/deu_projection.py), [hybrid_policy.py](../methods/stripv14/hybrid_policy.py), and [hybrid.py](../methods/stripv14/hybrid.py).

The shared principle for Attention and MLP is to preserve measured outputs, with action-specific proposals:

1. For Attention, score SVD DEUs using calibration-dependent output contribution and project them onto original coordinates.
2. For MLP, measure the output perturbation caused by quantization and rank channels by the smallest error. Retain SVD projections as diagnostics, without using format association to rank channels.
3. Propose physically executable structural or precision actions.
4. Evaluate the **actual action**, using separate deletion and quantization diagnostics.
5. Compare feasible joint candidates in a common final-model response space, at measured matched storage saving.

Attention uses **DEU-guided coordinate selection**; MLP precision assignment uses **quantization-output error**. Neither directly deletes singular components. Every source SVD component remains available when choosing the original coordinate subset. There is no source-DEU truncation followed by a second dimension reduction.

#### DEU importance and projection

For a local matrix $W=U\Sigma V^T$, a basic component score is

$$
s_i=\mathbb E_w\left[\left(\sigma_i v_i^Tx\right)^2\right].
$$

V component scores additionally include their effect through the corresponding O blocks. MLP Up scores include the original gate activity and Down-column gains; MLP Down scores use actual gated activations. These are contribution proxies, not independent nonlinear task losses. In particular, gating and downstream transformations can introduce interactions between components.

Normalize the component scores within each source block. The projected importance of an **output row** is

$$
I_j^{\mathrm{out}}=\sum_i\bar s_i U_{ji}^2,
$$

and that of an **input column** is

$$
I_j^{\mathrm{in}}=\sum_i\bar s_i V_{ji}^2.
$$

Diagnostics separately retain contributions from the highest-scoring DEUs covering 80% of normalized component energy and the remaining DEUs. This high/low split is diagnostic: neither set is deleted as a set of singular components. The sum of their projected contributions determines the proposal importance.

Attention uses output-row projections for Q/K/V and input-column projections for O. Q and K coordinate importances are aggregated across heads; rotary-pair members are kept or deleted together, preserving original frequencies. For each KV group, V importance and the corresponding query-head O importance select the same value coordinates. V rows and matching O columns are physically sliced, without an arbitrary eigenbasis rotation. O still maps back to the original residual width.

MLP uses the same projection principle: Up's left singular vectors and Down's right singular vectors map scored DEUs onto intermediate channels. Their normalized projected importances are averaged. Gate/Up rows and Down columns share the resulting channel membership. Original activations are not assumed to be individual DEUs.

#### Deletion and quantization have different perturbations

Deleting a contribution removes it in full; quantization retains an approximation. Their weight perturbations differ:

$$
\Delta W_{\mathrm{delete}}=-W_{\mathrm{unit}},
\qquad
\Delta W_{\mathrm{quant}}=\mathcal D(Q_4(W_{\mathrm{unit}}))-W_{\mathrm{unit}}.
$$

Consequently, a high-importance DEU/channel need not incur high quantization error. An exactly representable high-importance weight can have zero quantization perturbation. Conversely, a low-activity channel is not automatically a safe quantization choice.

For an MLP channel, the proposal computes the actual Gate/Up quantized activation $\widehat z_j$ and a quantized Down-vector reference. Its perturbation proxy is

$$
e_j=\mathbb E_w\left[\|D[:,j]z_j-\widehat D[:,j]\widehat z_j\|_2^2\right].
$$

The ordering score in revision v3 is the measured perturbation itself:

$$
q_j=e_j,
\qquad
Q_k=\operatorname*{arg\,min}_{Q:\,|Q|=k}\sum_{j\in Q}e_j.
$$

Thus the $k$ channels with the **smallest** output perturbations are proposed for INT4. Neither format/DEU association $I_j$ nor original contribution magnitude $c_j$ weights this ranking. The former v2 score $I_j e_j/(c_j+\epsilon)$ is superseded. Layer allocation estimates risk from the lowest-error third of channels, normalized by block-output energy, rather than from their original activation magnitude. This remains a capacity-allocation heuristic, not a globally optimal allocation.

Single-channel errors are an initial proposal: simultaneous quantization can introduce cross-channel interactions, so their sum is not assumed to equal the actual assembled MLP error. Full-matrix Down grouping is used for this cheap proposal; actual selected-column packing changes scale/padding groups, so the assembled narrow MLP is separately evaluated in its real representation.

Attention deletion diagnostics measure attention-map KL and relative attention-output error. MLP diagnostics measure actual relative MLP-output error after packed quantization. The defaults are attention-map KL 0.01, attention-output error 0.02, and MLP quantization-output error 0.05. These are distinct, configurable checks; their raw scores are not added as though they shared a physical unit. They are experimental thresholds rather than established optimal constants.

#### Common outcome for a fair tradeoff

For each finalist, execute its current compressed block and the **same unchanged remaining decoder, final normalization and LM head**. The fixed target is the original complete BF16 model, cached from the initial calibration pass. Also measure the no-current-action baseline: the original current block on the already compressed prefix, passed through that same suffix. On complete multiple-choice GISP calibration groups (including 2/3/4/5 choices), use the resulting answer-token loglikelihoods to form teacher and candidate choice posteriors.

The shared loss is

$$
L(a)=\mathbb E_x\left[D_{\mathrm{KL}}\left(p_T(\cdot\mid x)\|p_a(\cdot\mid x)\right)\right],
\qquad
R(a)=L(a)-L(\mathrm{no\ current\ action}).
$$

Candidates must satisfy the allocated storage target, including actual codes/scales/padding/index costs. Storage is used only to determine feasibility; it is not a divisor, reward, penalty or tie breaker in the selection score. Small storage differences inside the configured rounding tolerance receive no score bonus. Where full option groups are unavailable, the explicitly recorded fallback is KL of a full next-token distribution at a matched prediction position. Choice-posterior KL and next-token KL are different modes and must not be silently pooled across experiments.

Among candidates inside the hard structural/storage bounds, choose the smallest incremental original-teacher response KL. The separate action thresholds are diagnostic quality checks, not asymmetric weights or precedence rules in this ranking. The score can be negative if an action partially compensates previous compression drift; absolute cumulative KL is reported separately. Correct-answer margin drop and local block error are tie breakers. If the selected candidate fails any action threshold, retain its measured score **within the hard structural/budget bounds** and mark quality failure. No quality failure is labeled as a pass. If no structurally/byte-feasible candidate exists, raise an explicit infeasibility error.

Local block MSE remains a cheap pilot screen, not the final cross-operation objective. The shortlist contains at most three candidates and retains an Attention-intact / MLP-only anchor whenever feasible. Therefore this procedure is a bounded search with a common measured objective, not exhaustive or globally optimal allocation. The revised default requests up to 64 probes and retains whole question groups. Fit and selection alternate complete questions within each dataset; a question is never divided between the two. A single-group test fixture is explicitly marked as shared rather than called disjoint. All probes are training-side data; official scores never choose actions. Preserving teacher posteriors is not a proof of higher test accuracy, especially when the teacher itself answers incorrectly.

#### Attention protection at high total savings

Each layer may remove at most 25% of its original QK width and 25% of its VO width. An original width of 128 therefore retains at least 96; layer allocations remain adaptive, not fixed at 25%.

Let $S$ be the required whole-model saved bytes and $C_M$ the sum of exact achievable all-INT4 MLP savings. Define

$$
S_{A,\min}=\max(0,S-C_M),
\qquad
S_{A,\max}=\min\left(C_A,S_{A,\min}+0.02B_{A,0}\right).
$$

Here $C_A$ includes the per-layer width bounds. The extra 2% is a fraction of original **Attention storage**, not of all model weights. The allocator reserves future MLP capacity and remaining Attention budget and accounts for actual attainable width steps. It never silently relaxes these protections to satisfy an aggressive target.

For the existing Qwen3-4B layout, all-INT4 MLP weights save approximately 48.06% of original whole-model storage. Thus a 50% target needs at least approximately 8.27% Attention-storage reduction; the default global Attention limit is approximately 10.27%, compared with about 38% in the earlier failed 50% run. At 40% total saving, the default global Attention limit is 2%, compared with about 16% previously. These are capacity calculations and configured bounds, not measured accuracy improvements of this revision.

#### Reproducibility and diagnostics

New runs record algorithm identity, protection capacities/usage, both action-specific errors, absolute/incremental original-teacher response KL, the unnormalized selection score, and threshold status. Per-layer `compression_action_risks.csv` / `.png` display deletion and quantization diagnostics separately. Detailed SVD scores, high/low projections, selected coordinate memberships and MLP proposal errors are saved under `npz_artifacts`, not expanded into human-facing JSON.

The prior `legacy` policy remains available for controlled ablations. Source-validated resume requires an unchanged source fingerprint. A run already executing the earlier policy keeps that loaded implementation; these source changes apply to fresh runs and must not be retroactively mixed into its results.

### 1.2 Historical hybrid v1: QK/VO pruning with MLP BF16/INT4

The earlier hybrid method is available with `--compression hybrid_qkvo_w4 --hybrid-attention-policy legacy`, algorithm `hybrid_qkvo_prune_mlp_w4_v1`, in [stripv14/hybrid.py](../methods/stripv14/hybrid.py). This method addresses both dimension-pruning accuracy loss in MLPs and the overhead of mixed-precision attention projections. Historical runs are preserved in their existing method/run directories.

| Object | Compression action | Deployment |
| --- | --- | --- |
| QK | Independently choose the common Q/K per-head score width | Smaller dense BF16 Q/K matrices; original rotary pairs/frequencies |
| VO | Independently choose V width and corresponding O input width | Smaller dense BF16 V/O matrices; O returns to the original residual width |
| MLP | Select intermediate channels for packed INT4; retain all other channels in BF16 | Gate/Up rows and Down columns use the same membership; original total intermediate width |

Attention never has an INT4 branch in this method. A sensitive QK or VO pair can retain full width. There remains one attention score tensor and one softmax. No full rank-factor pair is introduced into attention inference. Value-space projections are folded into V and O.

#### Shared objective and progressive allocation

Every candidate is compared by the same block-output reconstruction criterion, with measured saved bytes as its resource constraint. This makes structural deletion and quantization comparable at matched storage, without treating a removed direction and a quantized channel as identical units.

First estimate layer weights from low-contribution MLP activation/output-vector energy relative to block-output energy, scaled by editable layer bytes. The inverse-square-root sensitivity multiplier is clipped to [0.5, 2]. This is a cheap layer-allocation heuristic, not a true Hessian or a global optimum. Remaining-layer capacities prevent the allocator from postponing an infeasible saving to the final layers.

For each layer in order:

1. Capture its original block on inputs produced by the already finalized compressed prefix.
2. Allocate its share of the remaining measured whole-model saving.
3. Search at most five legal aligned QK widths and five VO widths. Include full width. Reuse V decompositions within the layer; full source masks require no Q/K/O SVD.
4. For each width pair, calculate the MLP INT4 channel count that closes the remaining byte target. The exact padding-dependent storage table determines the count; no extra MLP channels are deleted.
5. Propose low-output-contribution channels using activation energy times Down-vector norm. Both Gate/Up rows and matching Down columns use this partition. This score proposes memberships; actual nonlinear block error ranks the resulting joint models.
6. Screen candidates using up to two fit probes, then compare the best three on the selection half of the probes. Default sixteen probes cover two round-robin task cycles: eight fit, eight select. The shortlist procedure trades exhaustive selection for lower construction cost.
7. Optionally compare an O residual-ridge correction fitted on fit probes, retaining the unrefitted version as a candidate. MLP weights are only sliced into channel branches and quantized; no Down reconstruction is applied to the quantized MLP.
8. Commit both modules before capturing the next layer.

CUDA candidates with structurally reduced attention must support a fused SDPA backend. Unsupported width/mask combinations are skipped and recorded; the method does not silently choose the math fallback. Full-width native attention remains an option if the MLP can supply the saving. This backend filter is not an assertion that all accepted widths have equal latency. Warm prefill/decode and likelihood-loop timing are still measured on the final student.

#### MLP computation and exact storage

Let $C$ and $Q$ be disjoint intermediate-channel sets whose union contains every original channel. Before quantization, splitting the gated MLP is algebraically exact:

$$
M(x)=D_Cz_C(x)+D_Qz_Q(x)+b_D.
$$

The BF16 branch retains the original Gate/Up/Down slices. The INT4 branch packs all three matching weight slices, then computes its gated activation using those quantized weights. Add the two branch outputs and the original Down bias once. Quantization makes this an approximation, but it does not remove channels or require output row scattering.

For hidden width $d$, intermediate width $m$, $n=|Q|$, group size $g$, unchanged bias storage $B_b$, and $n>0$, MLP storage is

$$
B_M(n)=6d(m-n)
+2n\left\lceil\frac d g\right\rceil\left(\frac g2+4\right)
+d\left\lceil\frac n g\right\rceil\left(\frac g2+4\right)+B_b.
$$

The first term is BF16 storage for all three high-precision slices; the next two terms count packed codes, FP32 scales and padding for Gate/Up and Down. Set $B_M(0)$ to the original measured MLP bytes. Packing Down's selected columns changes its input-group padding, so savings need not be monotonic at every individual channel increment. The implementation searches the exact storage table rather than assuming 75% saving per selected channel.

Channel memberships are not required at inference: the two branches store their corresponding weight slices in matching order. Detailed original-channel indices are exported to `npz_artifacts` for analysis. Persistent model bytes count all actual registered buffers, including attention rotary-coordinate indices, and preserve unchanged embedding/LM-head tying.

The global constraint remains

$$
B_F+\sum_\ell\left[B_{QK,\ell}(r_{qk,\ell})+B_{VO,\ell}(r_{v,\ell})+B_{M,\ell}(n_\ell)\right]
\le\lfloor(1-\rho)B_0\rfloor,
\qquad \rho\in\{0.2,0.3,0.4,0.5\}.
$$

The final measured saving must lie between $\rho$ and $\rho+0.005$. Candidates whose local overshoot would exceed their share of this tolerance are rejected. This is a whole-model **weight-storage** target, not a fixed INT4 fraction or a guarantee of equal peak-memory reduction.

#### Execution, evaluation and outputs

MLP CUDA execution uses `accel.w4a16` packed GEMMs without storing dense dequantized weight copies. BF16 activations and branch addition remain floating-point operations. CPU and `--reference-int4` use the reference dequantization path. The implementation uses `HybridMLP`, supports endpoint partitions (no INT4 or all INT4), and saves/reloads packed codes and scales with their original dtypes when checkpoint saving is explicitly requested.

GISP task definitions, prompts, full official splits and likelihood scoring remain unchanged; calibration, pilot screening and candidate selection consume training data only. HellaSwag uses `acc_norm`, other tasks use `acc`; BoolQ retains its passage and V14 retains corrected SIQA choices. Accuracy and resource profiling use the same final compressed model. Historical baseline datasets are not rerun.

The GPU0 campaign uses two tmux lanes: 0.2 → 0.3 and 0.4 → 0.5. Both finish 4B before either starts 8B; both finish 8B before 14B. New runs use:

```text
outputs/stripv14/{model}/save_{target}/hybrid_qkvo_w4/{run}/
logs/stripv14/{model}/save_{target}/hybrid_qkvo_w4/{run}/
logs/summaries/stripv14/{model}/hybrid_qkvo_w4/{run}/
npz_artifacts/stripv14/{model}/save_{target}/hybrid_qkvo_w4/{run}/
```

In addition to accuracy and resource comparisons, each target exports attention dimensions, MLP INT4 fractions, `hybrid_budget_allocation.png` / `.csv`, and precision-allocation plots. Numeric search traces and memberships are stored in NPZ artifacts. Local reconstruction scores and functional tests do not establish improved pretrained-model accuracy or speed; the official experiments determine those outcomes.

### 1.3 Full-width mixed-precision alternative

The implemented `--compression mixed_w4a16` alternative addresses the accuracy loss caused by structural dimension deletion. It keeps **all original attention heads, Q/K/V dimensions, rotary frequencies, Q/K normalization and MLP channels**. Each Q/K/V/O and Gate/Up/Down matrix can independently store selected output rows as packed INT4 and the other rows as original BF16. It uses the same whole-model 20/30/40/50% byte-saving targets. This is a separate V14 method, not an overwrite of structural results.

The split is directly in original weight rows, not a factorization into two full-rank SVD factors. Avoiding the extra factors avoids their storage overhead. Gate, Up and Down are independently quantized at fixed dimensions; this differs from V11's coupled two-narrow-MLP channel partition. Every activation, residual, attention map and KV cache remains in its existing floating precision.

For row memberships $I_{16}$ and $I_4$, the reconstructed linear output is

$$
y_{I_{16}}=XW_{I_{16}}^T+b_{I_{16}},
\qquad
y_{I_4}=X\mathcal D(Q_4(W_{I_4}))^T+b_{I_4}.
$$

Restore the two row sets to the original output order. BF16 rows are copied unchanged from the checkpoint; INT4 quantization is signed symmetric [-7,7] with packed nibbles and FP32 scales per 64 input weights. On CUDA, `accel.w4a16.linear` performs tiled packed dequantization inside the GEMM. The original dense BF16 copy of INT4 rows is not retained as deployed model state. CPU or `--reference-int4` uses the explicit dequantization reference. No latency speedup is assumed: two GEMMs, row ordering and kernel shape can add overhead, and these costs are measured.

For a projection with input width $d$, $n_4$ INT4 rows, $n_{16}$ BF16 rows, group size $g$, and $G=\lceil d/g\rceil$, its stored tensor bytes, excluding its unchanged bias, are

$$
B_{\mathrm{linear}}=2n_{16}d+n_4G(g/2+4)+8n_4.
$$

The last term counts persistent INT64 INT4 row indices. BF16 row indices are derived at execution and contribute temporary workspace, not persistent model storage. Biases, norms, embeddings, the LM head and every other model tensor are still included in the measured global total. Therefore the exact saving for one quantized row is

$$
\Delta B_{\mathrm{row}}=2d-G(g/2+4)-8.
$$

With no input padding and group size 64, the codes plus scales require 0.5625 bytes per INT4 weight before row-index overhead. Consequently the often-used $0.75q$ approximation is optimistic even for the editable weights, and it also ignores the unchanged model fraction. The implementation allocates measured bytes, rather than setting $q=\rho/0.75$.

Compression visits layers from first to last. At each original current block, capture inputs from the already quantized prefix. Input-weighted **actual quantization perturbation** proposes row orderings; an independent grid varies QK, VO and MLP byte shares. Every feasible allocation is evaluated with the same teacher-block output error on selection probes. The best candidate is committed before capturing the next layer. Only total storage saving is fixed: row memberships and QK/VO/MLP precision fractions are adaptive. A sensitive projection may remain entirely BF16 if the other projections meet the target.

The layer byte shares initially follow remaining eligible layer bytes, then update using the remaining measured global saving and future packing capacities. This version does not claim a globally optimal sensitivity allocation across layers. Each layer does compare multiple precision allocations by its actual nonlinear block error. Calibration uses training data only; official GISP tasks and scores are unchanged. Test accuracy improvement remains empirical.

Run a separate mixed-precision target from the project root:

```bash
GPU_ID=0 bash cmd/stripv14_reasoning/run.sh \
  --model Qwen/Qwen3-4B --compression mixed_w4a16 \
  --savings 0.2 0.3 0.4 0.5 --run v14_full_width_mixed_example \
  --baseline-history-run v13_gisp_accel_20261217_153430
```

The existing two-lane launcher accepts `--compression mixed_w4a16`, preserving the 0.2/0.3 and 0.4/0.5 groups and the 4B → 8B → 14B barrier. Its result roots use `mixed_w4a16` in place of `structural`. Per-target plots include `precision_allocation.png`, `precision_allocation_by_layer.png` and `precision_allocation.csv`, alongside the existing accuracy, latency and memory comparisons. Detailed row memberships and candidate-search arrays are placed in `npz_artifacts`. Checkpoint loading preserves packed UINT8 codes and FP32 scales.

## 2. Exact meaning of the four targets

Let $B_0$ be the original model's unique deployed tensor-storage bytes, measured with the BF16 checkpoint loaded. Count tied tensors once and preserve the original dtype of exceptional buffers. Let $B_\rho$ be the deployed compressed representation, including every persistent projection, bias, normalization parameter, quantization scale/code, and execution-required index/frequency table.

The savings ratio is

$$
\rho=1-\frac{B_\rho}{B_0},
\qquad
\rho\in\{0.2,0.3,0.4,0.5\}.
$$

| Target savings $\rho$ | Remaining total weight storage | Original/compressed storage factor |
| --- | ---: | ---: |
| 0.2 | 80% | 1.25× |
| 0.3 | 70% | 1.43× |
| 0.4 | 60% | 1.67× |
| 0.5 | 50% | 2.00× |

These targets are neither MLP-only compression ratios nor fractions of removed attention heads. They do not specify a GPU peak-memory reduction.

Partition baseline storage as

$$
B_0=B_F+B_A+B_M,
$$

where $B_F$ contains unchanged sections, $B_A$ attention-related storage, and $B_M$ MLP storage. New projections or per-head normalization parameters are charged to the section using them. A projection folded into another matrix is counted only in its deployed folded representation, not again as a hypothetical intermediate matrix.

The fixed section includes embeddings, the LM head, residual normalization and any unchanged tensors. Embedding/LM-head weight tying must be respected. The absolute feasibility bound is

$$
\rho\le 1-\frac{B_F}{B_0},
$$

and architectural minimum widths make the practical bound smaller.

### 2.1 Why equal local percentages do not meet a global target

If attention and MLP storage both shrink by a local fraction $s$, the whole-model savings are

$$
\rho_{\mathrm{actual}}=s\frac{B_A+B_M}{B_0}.
$$

With unchanged embeddings and other fixed weights, setting $s=\rho$ undershoots the requested whole-model target. If the two editable sections had the same local savings, they would instead need

$$
s=\rho\frac{B_0}{B_A+B_M}.
$$

V14 does not assume this uniform allocation. It measures the compiled attention saving and solves for the MLP remainder.

### 2.2 Budget closure

After compiling attention, let its actual deployed storage be $B_A'$. The remaining MLP budget is

$$
B_M^{\mathrm{target}}
=(1-\rho)B_0-B_F-B_A'.
$$

Equivalently, the MLP must save

$$
\Delta B_M=\rho B_0-(B_A-B_A').
$$

This equation, rather than the attention DEU count, determines the required MLP compression. If the remainder is infeasible, the joint attention/MLP allocation must be reconsidered; the run must not silently relabel an undersized compression as the requested target.

For illustration only, suppose the original storage shares are 23.5% attention, 66.9% MLP and 9.6% fixed, and suppose attention byte savings happen to equal $\rho$ locally. Then:

| Whole-model savings target | Attention saving as fraction of whole model | Required local MLP saving |
| --- | ---: | ---: |
| 20% | 4.7% | 22.87% |
| 30% | 7.05% | 34.30% |
| 40% | 9.4% | 45.74% |
| 50% | 11.75% | 57.17% |

The example demonstrates the accounting rule, not a prediction that pruning a given fraction of DEUs produces the same fraction of attention byte savings.

## 3. Common theoretical basis: detector, effector, and output contribution

For any linear projection $W$,

$$
W=U\Sigma V^T
=\sum_{i=1}^{r}\sigma_i u_i v_i^T.
$$

A DEU is one rank-one singular component. For a column-vector input $x$, its detector amplitude and output contribution are

$$
a_i(x)=\sigma_i v_i^Tx,
\qquad
c_i(x)=a_i(x)u_i.
$$

Removing source DEUs in set $S$ constructs

$$
\overline W=W-\sum_{i\in S}\sigma_i u_i v_i^T.
$$

Within a single unquantized projection, the orthogonality of the $u_i$ gives

$$
\mathbb E\left\|(W-\overline W)x\right\|^2
=\sum_{i\in S}\sigma_i^2\mathbb E[(v_i^Tx)^2].
$$

**Justification.** Expand the squared norm. Cross terms vanish because $u_i^Tu_j=0$ for distinct singular components. This identity concerns one linear projection before later nonlinearities; it is not a transformer accuracy guarantee.

A gated MLP also has an additive output decomposition,

$$
M(x)=\sum_j z_j(x)W_{\mathrm{down}}[:,j],
$$

with $z_j$ obtained from matched Gate/Up coordinates. A physical MLP-channel deletion removes one such contribution and the matching Gate/Up rows and Down column.

V14 therefore evaluates both modules by **the change their deletion causes in an important downstream representation**, rather than assuming a DEU and a neuron have identical cost or meaning. Attention DEUs and MLP channels remain distinct structural units; actual bytes provide the common resource currency.

## 4. Attention DEUs, head geometry, and counting

### 4.1 Head-local source decomposition

Use head-local attention blocks:

- $W_{Q,h}\in\mathbb R^{d_h\times d}$ for query head $h$.
- $W_{K,g},W_{V,g}\in\mathbb R^{d_h\times d}$ for KV group $g$.
- $W_{O,h}\in\mathbb R^{d\times d_h}$ for the O columns associated with query head $h$.

Here $d$ is residual hidden width and $d_h$ the original head dimension. A KV group serves $t=H_Q/H_{KV}$ query heads.

Perform an SVD on each block and record its original singular-component indices. This head-local DEU definition is explicit: the sum of head-local ranks is generally different from the rank of an SVD of the concatenated full Q or O matrix. Its counts must not be mixed with older whole-matrix DEU denominators.

The original attention DEU count is

$$
D_{A,0}=\sum_{\ell,p,h}\min(m_{\ell ph},n_{\ell ph}),
\qquad p\in\{Q,K,V,O\}.
$$

Count each shared K/V block once, not once per query head. For equal original head dimensions and full head-local ranks, a layer contributes $2(H_Q+H_{KV})d_h$ components.

### 4.2 Adaptive executable dimensions instead of a fixed source quota

The revised default is `joint_progressive_block_reconstruction_v2`. It does **not** impose a separate requirement to delete $\rho$ of the source singular components. That old quota could damage a projection and then damage it again when compiling its execution width. Source SVDs remain useful for deriving value bases and explaining detector/effector contributions; the executable reduced dimensions are selected directly.

For layer $\ell$, the independently searched dimensions are $r_{qk,\ell}$ and $r_{v,\ell}$. Q and K share the score dimension; V and the corresponding O inputs share the value dimension. QK and VO can have different dimensions, and either pair can remain at full width. Their full-width choices remain candidates when MLP compression can satisfy the allocated storage saving.

For projection $p$ with $H_p$ heads, reported structural direction counts are

$$
D_{p,\mathrm{removed}}=\sum_\ell H_{p,\ell}(d_{h,\ell}-r_{p,\ell}),
$$

where $r_Q=r_K=r_{qk}$ and $r_V=r_O=r_v$. These are **executable removed dimensions**, not a claim that this many original singular components were independently ablated. The result metadata records that definition. Their fraction need not equal the whole-model byte-saving target.

### 4.3 Three separate ledgers

Maintain all of the following:

1. Source DEU masks, when using the explicit legacy method; the revised default applies no extra source mask and records this ledger as empty.
2. Compiled structure: remaining heads, per-head score/value dimensions, effective matrix ranks, bucket/padding choices.
3. Actual deployed bytes: unique tensors after compilation and optional quantization.

A dense matrix with deleted singular directions can retain its original shape. Conversely, projecting a masked matrix into a legal smaller head geometry can introduce additional approximation. Consequently, report `source_deu_prune_ratio`, `compiled_rank_ratio`, and `head_dimension_ratio` separately. The final student must be evaluated after this compilation step.

## 5. The reduced attention forward

The residual width $d$ stays unchanged. A layer uses reduced query/key dimension $r_{qk}$ and value dimension $r_v$ per retained head:

$$
Q'\in\mathbb R^{B\times H_Q\times L\times r_{qk}},
\qquad
K'\in\mathbb R^{B\times H_{KV}\times S\times r_{qk}},
$$

$$
V'\in\mathbb R^{B\times H_{KV}\times S\times r_v}.
$$

For query head $h$ associated with group $g(h)$,

$$
A_h'=\operatorname{softmax}\left(
\tau_\ell Q_h'K_{g(h)}'^T+\mathrm{causal\ mask}
\right),
$$

$$
Z_h'=A_h'V_{g(h)}',
\qquad
Y_A'=\operatorname{Concat}_h(Z_h')W_O'^T,
$$

$$
W_O'\in\mathbb R^{d\times(H_Qr_v)}.
$$

Thus O maps the reduced internal representation directly back to the original width $d$. There is no reconstruction to the old head dimension before O and no full-width hidden tensor inserted merely to emulate the original matrix shape.

```mermaid
flowchart LR
    X[Residual input: d] --> Q[Q: Hq by rqk]
    X --> K[K: Hkv by rqk]
    X --> V[V: Hkv by rv]
    Q --> S[Reduced QK attention scores]
    K --> S
    S --> A[Attention times reduced V]
    V --> A
    A --> O[Folded O: Hq times rv to d]
    O --> R[Residual output: d]
    R --> M[Smaller Gate/Up/Down MLP]
```

Query and key dimensions must agree for each dot product, and K/V sharing must remain consistent with GQA. The value dimension can be mathematically different from the score dimension. PyTorch's documented SDPA shapes distinguish query/key width from value width, but supported fused backends impose additional restrictions; backend eligibility must be checked for the installed version. [PyTorch SDPA documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

## 6. Compiling Q/K without breaking RoPE

### 6.1 Why arbitrary projections need care

A generic learned orthogonal projection of Q/K need not commute with positional rotations. Similarly, selecting arbitrary individual coordinates can split a rotary pair. Simply changing `head_dim` and regenerating frequencies changes positional behavior beyond the intended source-DEU deletion.

Qwen3 also applies Q/K RMS normalization before RoPE. The locally installed implementation normalizes across the head dimension. Reducing that dimension changes the normalization denominator. Therefore, pre-normalization weight projection is not generally equivalent to projecting the original normalized Q/K. These operations require explicit calibration and error measurement. [Qwen3 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py)

### 6.2 Default projection: retained original rotary pairs

Use an even-width coordinate-selection matrix

$$
R_\ell\in\mathbb R^{d_h\times r_{qk,\ell}}
$$

that retains complete original rotary pairs. For split-half RoPE layouts, pair $i$ consists of original coordinates $i$ and $i+d_h/2$, not necessarily adjacent array entries. Reorder retained coordinates into the compact layout expected by the rotary kernel.

For masked source weights, compile

$$
W_{Q,h}'=R_\ell^T\overline W_{Q,h},
\qquad
W_{K,g}'=R_\ell^T\overline W_{K,g}.
$$

Use the original selected frequencies. Do not recalculate a new frequency schedule from $r_{qk,\ell}$ alone.

If $\mathcal R_t$ denotes the original rotary transformation and $\mathcal R_t'$ the retained-pair transformation,

$$
R_\ell^T\mathcal R_t=\mathcal R_t'R_\ell^T.
$$

**Proof.** RoPE acts independently on each original two-coordinate rotation plane. Selecting whole planes and preserving their rotation angles commutes with applying those rotations. ∎

This establishes positional consistency of pair selection. It does not prove preservation of discarded dot-product contributions or head-normalization statistics.

### 6.3 Normalization and attention temperature

For models with head RMS normalization, select the corresponding normalization gains and use a reduced-width head norm. Calibrate its effect against the teacher on training inputs; this is an approximation, not an identity. Record the new normalization shapes and parameter storage.

Begin with the original score scale,

$$
\tau_\ell=1/\sqrt{d_h},
$$

rather than automatically switching to $1/\sqrt{r_{qk,\ell}}$. A different scale can be fitted on guide data as a separately recorded correction. For example, a positive layer-level scalar minimizing squared score error has the unconstrained solution

$$
\beta_\ell^*
=\frac{\langle S_{\mathrm{student}},S_{\mathrm{teacher}}\rangle}
{\|S_{\mathrm{student}}\|_F^2+\epsilon},
$$

using finite, unmasked calibration entries. Any positivity constraints or clipping must be declared. Fold a fixed scalar into query gains/weights when mathematically valid, otherwise count and benchmark its runtime operation.

The query/key support dimensions are coupled even when Q and K have different source-DEU deletion counts. Different head-local source masks can be compiled into one common legal score width. Any additional error from that conversion belongs to the compiled student, not to the source-DEU mask alone.

## 7. Compiling V and O together

For each shared KV group, let

$$
P_g\in\mathbb R^{d_h\times r_v},\qquad P_g^TP_g=I.
$$

Choose the retained value subspace from the masked V projection's output range, optionally augmented or selected using O-weighted calibration error. Compile

$$
W_{V,g}'=P_g^T\overline W_{V,g},
\qquad
W_{O,h}'=\overline W_{O,h}P_{g(h)}.
$$

For row-vector token activations, this gives

$$
A_hV_gP_gP_g^T\overline W_{O,h}^T.
$$

**Exactness condition.** If every masked V activation lies in the retained subspace, $V_g=V_gP_gP_g^T$, the folded V/O pair exactly preserves the masked value-path output for unchanged attention probabilities. An SVD basis spanning the complete retained V output range satisfies this condition for a bias-free source projection. If a V bias exists, include its direction in the subspace or measure its projection error.

**Proof.** A constant channel projection commutes with multiplication by the token-to-token attention matrix. Substitute the subspace identity and associate the matrix multiplications. ∎

If a smaller value subspace is used, evaluate the lost output contribution after O. A low-energy value direction can still be amplified by O, so V-only energy is insufficient.

The projection matrices should be folded into the deployed V and O weights whenever possible. O's output width remains $d$ throughout. No claim is made that the folded O equals the original output on arbitrary inputs outside the retained value subspace.

## 8. Adaptive allocation across Q, K, V and O

Source-DEU ranking is free to favor different projections and layers. Compilation imposes dependency constraints:

| Candidate family | Required coupling |
| --- | --- |
| Q or K source-DEU removal | Recheck the common Q/K execution width, rotary pairs, normalization and score error |
| V source-DEU removal | Recompute the shared value subspace and corresponding O input representation |
| O source-DEU removal | Reevaluate output importance of retained V directions and the compiled O representation |
| Whole KV-group removal | Delete the associated Q heads, K/V blocks and O columns together |
| Q/K dimension reduction | Use the same retained rotary-pair coordinates for its interacting Q/K heads |
| V dimension reduction | Reduce O's matching input width; preserve O's output width |

Adaptive Q/K/V/O allocation does not mean four unrelated internal dimensions or four independent uniform percentages.

For a practical first implementation, use one $r_{qk,\ell}$ and one $r_{v,\ell}$ per layer, shared in shape across that layer's heads. Source masks and value bases can still differ by head/group. This keeps the attention tensor rectangular and avoids a separate attention kernel for every individual head width. More heterogeneous widths are an optional ablation with explicit bucketing/padding costs.

Use hardware-validated dimension candidates, for example multiples of 16 within the original head dimension, rather than assuming every integer is equally efficient. If the selected fused backend requires equal score/value dimensions, constrain $r_{qk,\ell}=r_{v,\ell}$. Independent dimensions are permitted only for an explicitly tested backend; a silent slow fallback does not count as a successful speed optimization.

### 8.1 Dense versus factorized compiled projections

An independently pruned source matrix can have rank smaller than its compiled output width. The compiler may store either its folded dense matrix or a two-factor low-rank representation. Select between them using actual tensor bytes and measured latency.

For a dense $m\times n$ BF16 matrix, a rank-$r$ two-factor BF16 representation saves storage only when

$$
r(m+n)<mn,
$$

before adding any separate singular values or metadata. A source-DEU deletion with unchanged dense shape has no automatic deployed-byte saving. Factorization adds an extra GEMM, so satisfying this inequality is not a latency guarantee.

Reject representations that pad/expand back to the original attention width before the actual attention products. Any required padding must be reflected in both the deployed byte count and the executed dimension count.

## 9. How MLPs meet the remaining budget

### 9.1 Primary variant: smaller dense gated MLPs

Choose a retained channel set $J_\ell$ with size $m_\ell'$ and construct

$$
W_{g,\ell}'=W_{g,\ell}[J_\ell,:],\quad
W_{u,\ell}'=W_{u,\ell}[J_\ell,:],\quad
W_{d,\ell}'=W_{d,\ell}[:,J_\ell].
$$

The output remains width $d$. For a bias-free BF16 layer with hidden width $d_\ell$, storage is

$$
B_{M,\ell}'=6d_\ell m_\ell'\ \mathrm{bytes}.
$$

A deleted channel saves $6d_\ell$ bytes across matched Gate, Up and Down weights. Include biases when present. Channel widths are allocated globally by calibrated loss and byte cost; individual layers need not have the same pruning fraction.

Because SiLU and the Gate/Up product are nonlinear, a generic intermediate-space rotation cannot simply be folded through them. Actual channel deletion is the default shape-reduction primitive. Source DEU statistics can guide selection, but they do not make arbitrary projected SwiGLU equivalent to its original computation.

### 9.2 Optional output compensation

After choosing a smaller width, a closed-form ridge fit may adjust Down to reconstruct teacher outputs from retained gated activations:

$$
D'^T=\arg\min_A\|Z'A-Y_{\mathrm{teacher}}\|_F^2+\lambda\|A-D_0^T\|_F^2.
$$

Use stable solves and a primal or dual formulation appropriate to calibration size. This changes the parameter values without changing their count. It is an explicit data-fitted compression operation, not an exact slicing identity. Report it as calibrated reconstruction rather than claiming that every weight is an untouched checkpoint slice.

No gradient-based finetuning or optimizer is required. This does not mean that calibration-fitted projections/scalars are mathematically unlearned; they are data-derived parameters and must be documented.

### 9.3 Matched-storage mixed-precision control

For comparison with V13, an unpruned MLP with INT4 fraction $f$ has ideal weight-storage saving

$$
s_M=\frac34 f.
$$

With the existing 64-weight groups and FP32 scales, ignoring padding,

$$
s_M\approx f\left(1-\frac{4.5}{16}\right)
=0.71875f.
$$

Therefore, matching a structural MLP saving $s_M$ approximately requires

$$
f\approx\frac{s_M}{0.71875}.
$$

Use actual packed bytes to finalize the match. If $f>1$, this quantization-only control is infeasible under the stated attention configuration. Do not silently change the global target or compare a larger quantized model with a smaller structural model as though their budgets were equal.

For example, 90% INT4 MLP weights approximately match a 64.69% local BF16 MLP-weight saving when scales are counted. They do not match deleting 90% of the MLP, and they do not imply the same whole-model saving or compute reduction.

## 10. Joint importance criterion

Use the same calibration examples, teacher and downstream criterion for attention and MLP candidates. Let $F_\ell$ denote a complete decoder block and let $\widehat F_\ell^{(a)}$ denote a candidate compiled student action. Define

$$
E_{\mathrm{block}}(a)
=\frac{\mathbb E\|\widehat F_\ell^{(a)}(x)-F_\ell(x)\|^2}
{\mathbb E\|F_\ell(x)\|^2+\epsilon}.
$$

Optionally add the V13-style penalty outside a format-associated MLP output subspace, but keep an unweighted content-preservation term. A format-related direction is not automatically safe to delete.

On training-side held-out questions, compare candidate continuation distributions and correct-answer margins:

$$
\mathcal L(a)=
\lambda_b E_{\mathrm{block}}(a)
+\lambda_k D_{\mathrm{KL}}(p_T\|p_a)
+\lambda_m\mathbb E[\max(0,m_T-m_a)].
$$

The teacher is the original model for cumulative task comparison. A local reference using the currently compressed prefix is also useful for estimating the next action's incremental error, but must not replace the original teacher for measuring cumulative drift.

For an attention candidate, recompute its output after the current compressed MLP. For an MLP candidate, use inputs produced by the current compressed attention. This is the concrete coupling between the two modules.

Candidate selection minimizes the measured loss within the feasible storage set:

$$
a^\star=\arg\min_{a\in\mathcal A_{\mathrm{feasible}}}\Delta\mathcal L(a),
\qquad
B(a)\le B_{\mathrm{target}}.
$$

Storage defines feasibility only. Do not divide the loss by saved bytes/MiB or reward a candidate merely for saving more storage. Before finalizing shape choices, measure kernel latency and record execution regressions separately. The limited candidate search is not a proof of a globally optimal accuracy/latency allocation.

## 11. Implemented joint progressive construction and budget closure

The explicit `--compression structural` algorithm is implemented in `stripv14/progressive.py`; `--legacy-compression` explicitly selects the earlier attention-first implementation. Changing algorithms requires a fresh run. The compression remains structural BF16 and preserves the four whole-model storage targets.

For each fresh model:

1. Capture task-balanced, training-only calibration features. Estimate layer sensitivity from low-contribution MLP channels relative to full block-output energy. Initial byte-allocation weights are editable layer bytes times an inverse square-root sensitivity, clipped between 0.5 and 2 times the byte weight. This is an allocation heuristic, not a globally optimal sensitivity estimate.
2. Visit layers strictly from first to last. Before processing layer $\ell$, all previous layers have their **final joint Attention+MLP students**, while the current layer is still original. Capture the original current block on the inputs produced by that compressed prefix. It is the local teacher for every candidate at that layer.
3. Allocate a share of the remaining measured global saving according to remaining layer weights. Capacity bounds reserve enough achievable saving in future layers. The allocation is adaptive across layers; it is not a fixed local percentage.
4. Search legal QK and VO widths independently, including full width. For each pair, compute the MLP channel count needed to achieve the same local byte target. Include actual normalization, bias and rotary-index bytes. Reject candidates outside minimum widths or with excessive byte overshoot.
5. Rank MLP channels by activation energy times the squared norm of their Down output vector. This is a cheap output-contribution proposal, not the final candidate score. Compile attention without first imposing an additional singular-component deletion mask.
6. Compare all feasible compiled joint candidates using the **same full block-output reconstruction error** on selection probes. Keep the best three unrefitted candidates.
7. For those candidates, compare unchanged weights, O-only reconstruction, Down-only reconstruction and both reconstructions. Fit correction weights on the fit probes and select using separate probe examples when at least two are available. Keep the unrefitted candidates as fallbacks. Default 16 probes cover two round-robin cycles of eight tasks: the first eight fit, the next eight select. Smaller custom probe counts may not cover every task.
8. Commit the winning Attention+MLP block before capturing layer $\ell+1$. Never prune all attention layers first and only then start pruning MLPs.
9. Assert the measured whole-model byte target and tolerance. Apply the existing disjoint training search/verification checks, and evaluate/profile **that same final compressed model** on the full official datasets.

For teacher block $F_\ell$, candidate block $\widehat F_\ell$ and the compressed-prefix input $h_\ell$, the common selection objective is

$$
E_\ell=\frac{1}{|\mathcal V_\ell|}\sum_{x\in\mathcal V_\ell}
\frac{\|\widehat F_\ell(h_\ell(x))-F_\ell(h_\ell(x))\|_F^2}
{\|F_\ell(h_\ell(x))\|_F^2+\epsilon}.
$$

Candidates at one layer meet the same allocated saving, up to less than one MLP channel of rounding. Therefore minimizing $E_\ell$ compares attention and MLP changes at approximately matched storage cost. QK and VO no longer compete using separately normalized per-head singular-energy scores. Their nonlinear interaction, normalization, attention map and compressed MLP are included in the measured block output.

### 11.1 Reconstruction with a pretrained-weight prior

O reconstruction uses candidate attention values as inputs and original attention outputs as targets. Down reconstruction uses **candidate** gated activations as inputs and the original block output minus the candidate post-attention residual as targets. It can therefore compensate both MLP deletion and residual attention error.

For retained/folded pretrained weight $W_0$, fit inputs $X$ and targets $Y$, solve a correction rather than replacing the weight with a zero-prior minimum-norm fit:

$$
\Delta W^T=X^T(XX^T+\lambda I)^{-1}(Y-XW_0^T),
\qquad W=W_0+\Delta W.
$$

Subtract any unchanged output bias from $Y$ first. Set $\lambda$ to the configured ridge coefficient times the mean diagonal of $XX^T$, with a positive numerical floor. This solves ridge regression around $W_0$, preserves its action outside the fitted input subspace, and limits unconstrained changes with few calibration tokens. It does not guarantee improved test accuracy.

Q/K RMSNorm gains are also calibrated to the original selected-coordinate normalized outputs, with per-coordinate correction ratios clipped to [0.5, 2]. Original rotary coordinate pairs, frequencies and attention scaling remain preserved; the optional global score-temperature fit is still guide-only.

### 11.2 Guarantees and limitations

The winning block has selection error no greater than any retained unrefitted feasible candidate, because those candidates remain in the final comparison set. This is a finite-candidate, local selection property, **not a theorem about held-out task accuracy or globally optimal pruning**. Approximate layer-budget allocation, limited calibration coverage and distribution shift remain possible failure sources.

The official evaluator is unchanged: GISP's local lm-evaluation-harness supplies the task data, prompt construction, continuation requests and metric processing. BoolQ includes its passage; HellaSwag uses `acc_norm`, and other tasks use `acc`. No chat template is inserted. Full official test splits, or validation where a test split is unavailable, remain separate from compression decisions. The V14 SIQA rendering correction is retained.

Default minimum per-head width is 32 with 16-dimension alignment; MLP minimum width is 25% of the original. QK/VO are independent by default; `--couple-score-value` constrains them for an explicit backend ablation. The global budget tolerance remains 0.005. Profiling records any fused-kernel fallback instead of assuming unequal widths are equally fast.

## 12. Cost model and expected computational effects

For one layer with equal per-layer dimensions and unchanged head counts, bias-free attention projection parameters are

$$
P_A'=d(H_Q+H_{KV})r_{qk}
+d(H_{KV}+H_Q)r_v.
$$

If $r_{qk}=r_v=r$, this reduces to

$$
P_A'=2d(H_Q+H_{KV})r.
$$

The original expression replaces $r$ by $d_h$. This proportional relationship concerns the chosen dense folded representation, not arbitrary DEU masks or factorized alternatives.

For a prefill sequence of length $T$, approximate attention matrix-product work is

$$
\mathrm{FLOPs}_{QK}\approx2BH_QT^2r_{qk},
\qquad
\mathrm{FLOPs}_{AV}\approx2BH_QT^2r_v.
$$

Masking, kernel algorithms and causal triangular evaluation affect actual executed work. Projection FLOPs are proportional to their reduced matrix dimensions. Softmax still operates over token pairs, so feature pruning does not remove the sequence-length-square dependence.

For cached inference of context length $S$, stored K/V elements per layer are approximately

$$
BH_{KV}S(r_{qk}+r_v).
$$

Multiply by cache dtype bytes and include allocator/layout overhead for an actual memory estimate. This KV-cache reduction is distinct from the total **weight-storage** target.

Physical MLP width reduction changes projection work from approximately $6BTdm$ to $6BTdm'$ FLOPs for a bias-free gated MLP. Kernel alignment, occupancy and launch overhead can prevent proportional latency improvements.

The new O still emits $d$ values per token. The residual stream and most residual activations therefore do not shrink by the same ratio as internal attention/MLP dimensions.

## 13. What can be proved and what remains empirical

### 13.1 Linear source-DEU error

The projection-level energy identity in Section 3 is exact for the unquantized SVD decomposition. It justifies using detector amplitude and singular-vector effect as an initial risk estimate. It does not account for Q/K normalization, RoPE compilation, softmax or later MLP nonlinearities.

### 13.2 Query/key error interacts

For fixed score scaling and perturbations $\Delta Q,\Delta K$,

$$
(Q+\Delta Q)(K+\Delta K)^T-QK^T
=\Delta QK^T+Q\Delta K^T+\Delta Q\Delta K^T.
$$

The cross term shows why independently small Q and K reconstruction losses need not yield an equally small score perturbation. Measure the actual joint attention scores and block output.

### 13.3 Source pruning and compilation are different errors

Let $F_T$ be the teacher, $F_S$ its source-DEU-masked representation, and $F_C$ the compiled reduced-dimension student. Then

$$
\|F_C-F_T\|\le\|F_C-F_S\|+\|F_S-F_T\|.
$$

This triangle inequality explains the need to measure both selection error and projection/normalization compilation error. Keeping only the source-DEU loss can understate the final model change.

### 13.4 Budget closure is arithmetic, not an accuracy theorem

If the measured representation satisfies

$$
B_F+B_A'+B_M'\le(1-\rho)B_0,
$$

then the total weight-storage target is met by definition. This proves a memory-accounting property. It does not prove a corresponding peak-memory reduction, speedup, or preserved task score.

| Claim | Status |
| --- | --- |
| Whole-model weight savings match the declared byte inequality | Checkable invariant after compilation |
| Original RoPE-pair selection preserves retained rotation angles | Proven under the stated coordinate/frequency mapping |
| V/O folding preserves outputs on a fully retained V subspace | Proven under the stated subspace condition |
| Head RMS normalization commutes with dimension reduction | False in general |
| A fraction of removed DEUs equals the same fraction of bytes | False in general |
| O restores the original residual width | Structural shape invariant |
| O restores the original numerical output for arbitrary inputs | Not guaranteed |
| Greedy global allocation is jointly optimal | Not guaranteed |
| Lower feature dimensions always produce proportional speedup | Not guaranteed |
| Equal bytes imply equal accuracy or peak GPU memory | Not guaranteed |

## 14. Calibration, evaluation and fair comparison

### 14.1 Shared compressed model per target

Prefer one compressed student per model and target, reused across all evaluated datasets. This prevents each dataset's score from representing a different hidden compression configuration.

A proposed deterministic training-only split per task is 16 guide, 64 search and 32 verification examples, sampled without overlap with seed 25252. Across eight tasks this gives 128 guide, 512 search and 256 verification examples, with balanced task contribution. These are V14 design defaults, not the historical V13 split sizes. Record selected indices, masks, tokenization and task weights.

Quality thresholds and loss weights must be fixed before official evaluation. Official test/validation examples are not used to choose DEUs, dimensions, projections, scalars or MLP widths.

### 14.2 Evaluation protocol

Use the GISP-style continuation-likelihood protocol established in V13, with explicit task templates and primary metrics. Before V14 calibration or evaluation, independently audit actual candidate strings and correct the known local SIQA literal-placeholder defect. The corrected SIQA protocol needs its own fingerprint; it must not be merged with the old defective SIQA numbers.

Store request hashes and evaluate complete labeled splits, retaining duplicates as specified by the source task. Report task-level accuracy and the declared aggregate rather than selecting only favorable datasets.

### 14.3 Matched-budget experiment families

At each of the four total savings targets, compare:

| Family | Attention | MLP |
| --- | --- | --- |
| V14 primary | Adaptive DEU pruning plus reduced dimensions | Adaptive structural channel pruning |
| Matched mixed precision | Same compiled attention when isolating the MLP representation | BF16/INT4 allocation matched to remaining actual bytes |
| Structural control | Uniform or magnitude-based legal attention reductions | Structural widths matched to total bytes |
| MLP-only control | Original attention | Structural or mixed-precision MLP compression, only when globally feasible |
| Original reference | Original attention | Original BF16 MLP |

When isolating the attention selector, hold the global byte budget and MLP policy fixed. When isolating a kernel implementation, use the exact same compressed weights, masks and inputs. A faster GEMM backend is an execution ablation, not evidence that a different pruning selector is better.

### 14.4 Timing and memory

Measure both complete likelihood-loop time and isolated model forward. Separate prefill from cached decode. For isolated comparisons, use equivalent GPU conditions, explicit warmup, repeated trials and medians/dispersion; exclude JIT compilation from steady-state timing and report cold-start cost separately if needed.

Report deployed weight bytes, process peak allocated/reserved GPU memory, KV-cache memory, and batch/sequence lengths separately. Release teacher factors and calibration-only tensors before deployment-memory measurement. Do not retain duplicate reference modules merely for restoration and call their extra storage compressed-model deployment memory.

Use the same final compressed representation for accuracy and resource measurement; do not run an independently selected pruning configuration for each measurement.

## 15. Architecture and implementation requirements

1. Read actual `head_dim`; do not assume $d/H_Q$ equals the model's head dimension. For example, the local Qwen3-4B config has hidden width 2560, 32 Q heads, 8 KV heads and head dimension 128.
2. Preserve GQA group membership and keep Q/K execution dimensions consistent.
3. Represent per-layer score and value dimensions explicitly; one unchanged global config field is insufficient for heterogeneous layers.
4. Preserve retained original rotary frequencies and pair ordering. Provide custom rotary tables when layer dimensions differ.
5. Handle head normalization as part of the compiled student, including any extra gains and their costs.
6. Implement O for input width $H_Qr_v$ and output width $d$; account for any head-group deletion separately.
7. Use dense reduced matrices or justified smaller factors, not zero masks on unchanged dense kernels.
8. Test the chosen SDPA/FlashAttention backend, rectangular feature dimensions, masks, padding and causal behavior. Record actual dispatch and reject hidden slow fallbacks in latency comparisons.
9. Allocate per-layer KV caches using actual K/V widths. Validate cache growth, position IDs and cached generation; a correct no-cache prefill is insufficient.
10. Define checkpoint serialization/reload for per-layer masks, projections and frequency maps before treating a student as deployable.

Suggested correctness gates include zero-compression reconstruction, RoPE-pair commutation, full-subspace V/O folding, physical-shape checks, target-byte closure including tied tensors, complete evaluation counts, finite outputs, and cached-decode consistency. Accuracy preservation and speedup remain separate empirical gates.

## 16. Outputs and required plots

Proposed layout:

```text
outputs/stripv14/{model}/save_{0p2|0p3|0p4|0p5}/{method}/{run}/
  run_config.json
  budget.json
  architecture.json
  metrics.json
  {dataset}/predictions.jsonl

logs/stripv14/{model}/save_{target}/{method}/{run}/
  experiment.log
  budget_summary.csv
  accuracy_by_dataset.csv
  latency_memory.csv

logs/summaries/stripv14/{run}/
  accuracy_vs_total_savings.png
  latency_vs_total_savings.png
  model_memory_vs_total_savings.png
  peak_memory_vs_total_savings.png
  attention_deu_allocation_by_projection.png
  attention_dimensions_by_layer.png
  mlp_widths_by_layer.png
  budget_decomposition.png
  comparison.csv

npz_artifacts/stripv14/{model}/save_{target}/{method}/{run}/
  source_deu_masks/
  calibration_arrays/
  singular_vectors/
  search_trials/
```

`budget.json` must include original and deployed bytes, frozen bytes, attention/MLP section costs, projection/scale/index overheads, target and actual savings, source-DEU deletion counts by Q/K/V/O, dimension/rank ratios, and target tolerances. `architecture.json` records retained heads, score/value dimensions, original rotary-frequency indices, folded/factorized layouts and MLP widths.

All comparison plots use **actual whole-model weight savings** on the horizontal axis, with requested targets also recorded. The attention allocation plot shows global adaptivity across Q/K/V/O and layers; it must not imply four fixed equal quotas. Latency plots identify batch, context length, prefill/decode, backend and measurement conditions.

The primary comparison is therefore: **at the same verified total deployed weight-storage budget, how much accuracy, actual forward latency, and peak inference memory does each attention–MLP allocation retain?**


## 17. Implementation entry points and validation

| File | Responsibility |
| --- | --- |
| [run_stripv14.py](../run_stripv14.py) | Four-target CLI, shared training roles, baseline/quality checks, official evaluation and outputs |
| [stripv14/layers.py](../methods/stripv14/layers.py) | Reduced Q/K/V/O forward, retained-frequency RoPE, dense smaller MLP, explicit SDPA dispatch |
| [stripv14/allocation.py](../methods/stripv14/allocation.py) | Head-local DEU masks, value subspaces, score widths and byte-aware MLP plans |
| `stripv14/progressive.py` | Joint per-layer QK/VO/MLP search, output correction and measured budget assertions |
| `stripv14/runtime.py` | Settings, structural MLP primitives and explicit legacy dispatch |
| [stripv14/calibration.py](../methods/stripv14/calibration.py) | Visible training positions, complete-block probes, current-prefix refresh |
| [stripv14/data.py](../methods/stripv14/data.py) | Balanced disjoint guide/search/verify indices and reproducible manifests |
| [stripv14/evaluation.py](../methods/stripv14/evaluation.py) | Independent GISP task configuration with corrected SIQA choices |
| [stripv14/profiling.py](../methods/stripv14/profiling.py) | Warm prefill and fixed-context cached-decode forward measurements |
| [stripv14/checkpoint.py](../methods/stripv14/checkpoint.py) | Reduced-architecture save/reload, tied tensors and original RoPE state |
| [stripv14/plots.py](../methods/stripv14/plots.py) | Actual-budget score/resource curves and allocation diagnostics |

Run the primary method from the project root:

```bash
GPU_ID=0 bash cmd/stripv14_reasoning/run.sh \
  --model Qwen/Qwen3-4B --savings 0.2 0.3 0.4 0.5 \
  --run v14_joint_progressive_qwen4b --baseline-history-run v13_gisp_accel_20261217_153430
```

`run_reasoning.py --mode stripv14` also dispatches to the new entry point. Source-validated `--resume` skips complete targets and rebuilds incomplete targets. A changed source fingerprint requires a new run. Actual output roots are `outputs/stripv14/{model}/save_{target}/structural/{run}` and `logs/summaries/stripv14/{model}/structural/{run}`; detailed membership arrays are in `npz_artifacts`.

`--require-fused-attention` rejects unsupported CUDA shape/mask combinations; otherwise any math fallback is warned and counted. Masked Efficient SDPA uses an aligned bias-buffer stride without padding the actual K/V sequence back to a larger attention dimension. Default score/value widths are independent and selected with the compressed MLP at matched local bytes. `--couple-score-value` is an explicit constrained ablation.

The guide cap is distributed across examples to preserve task balance. The default 128 sampled positions across 128 guide questions uses one deterministic position per example; increasing `--max-positions` increases position coverage. Up to sixteen complete guide examples provide block probes by default, covering two round-robin examples of each task for separate fit and selection roles. Actual sample counts are recorded in the budget metadata.

The following checks exercise actual model forwards rather than a mirror of the allocation formulas:

- [tests/test_stripv14.py](../tests/test_stripv14.py): all four byte targets, original-width attention reconstruction, padded/cached chunk inference, sliding-window caches, unequal Q/K and V dimensions, nonstandard Qwen query width, frozen embeddings and bitwise checkpoint roundtrip.
- [tests/check_stripv14_evaluation.py](../tests/check_stripv14_evaluation.py): balanced training roles and two official examples of all eight tasks, evaluated through a compressed small model and checked against GISP's own evaluator using the corrected task definitions.
- CPU/CUDA CLI smoke mode: end-to-end target construction, prefill/decode profiling, artifact export, and plots using a small random model. These outputs are synthetic functional checks, not evidence of real-model task accuracy or acceleration.

All formulas use dollar-sign Markdown delimiters. The implemented structural path is separate from V13, and the SIQA correction is isolated to V14's task instances.


### Historical baseline reuse in the Qwen3 GPU0 launch

The current launcher `cmd/stripv14_reasoning/grouped_qwen3_gpu0.py` starts two GPU0 tmux lanes: 0.2 then 0.3, and 0.4 then 0.5. Both lanes finish Qwen3-4B before either advances to Qwen3-8B, and both finish 8B before advancing to 14B. It enables forward prefill/decode profiling and official likelihood-loop latency/memory recording.

The current comparison launch imports prior results with `--baseline-history-run v13_gisp_accel_20261217_153430` and does not pass `--evaluate-baseline`. Existing BF16/INT8/INT4 and available V13 mixed-precision results are read without rerunning their official datasets. Fresh teacher evaluation is restricted to the V14 training-side search/verification roles required for cumulative quality checks.

[stripv14/history.py](../methods/stripv14/history.py) records source hashes, missing datasets, scoring compatibility and storage values. The corrected V14 SIQA score is not compared with old literal-placeholder SIQA scores. Older answer-letter evaluations can provide weight-storage references, but are not substituted for compatible continuation-scoring accuracy or timing. Available historical Qwen3-4B forward-pilot measurements are displayed separately from full likelihood-loop timings.

Historical baselines and new model lanes have different GPU contention, warmup, compilation and allocator histories. Comparison tables expose this mismatch; they retain raw observations without claiming controlled hardware speedups. Baseline graphs and per-dataset results update as V14 work finishes. No missing historical score is filled with a fabricated value or a newly scheduled baseline run.


## Layerwise dimension reporting

The hybrid experiment emits `layer_compression.csv` and line plots immediately after constructing the final compressed model, before official evaluation. `attention_dimensions_by_layer.png` reports original/retained/removed per-head widths and total Q/K/V output and O input dimensions. O output remains the original residual hidden width. `mlp_dimensions_by_layer.png` reports original/retained intermediate width, BF16 channels, INT4 channels and actual removed channels. INT4 channels remain present; the hybrid MLP has zero removed channels. `layer_compression_dimensions.png` combines the dimension views, and `layer_storage_savings.png` compares attention and MLP saved bytes by layer. All use zero-based layer indices.

These files live with the other per-target figures in `logs/summaries/stripv14/{model}/hybrid_qkvo_w4/{run}/save_{target}/`. The underlying data are actual committed layer metadata, not nominal requested percentages.


## Dedicated OBQA experiment with native GISP preprocessing

The dedicated Qwen3-4B run uses `--tasks obqa --calibration-protocol gisp_obqa --seed 0 --gisp-max-tokens 73142`, with only V14 saving targets 0.2 and 0.3. `73142 = 512000 // 7` is the OBQA token share of the checked GISP `cmqa_no_pad` reference configuration; it is explicitly recorded, not inferred from a fixed question count. Fresh `baselinebf16`, `baseline8bit` and `baseline4bit` control runs quantize MLP weights only, preserve attention, and evaluate the same complete 500-question OBQA test split. No historical baseline score is substituted.

`stripv14/gisp_obqa.py` executes the original `get_openbookqa`, sequence-length estimator and wrapper definitions from the local GISP source. Only the HF cache alias (`allenai/openbookqa` to its cached `openbookqa` alias) and cache directory are adapted; the function bodies and returned token IDs, labels, option order, positive flags and padding are unchanged. Native tensor hashes and GISP source hashes are recorded. All four options are used, including the three negative options. Any variable actual input lengths produced by the original builder are retained; artifacts store flattened arrays plus offsets without adding a new truncation/padding policy.

The input adapter derives attention visibility from the final supervised answer token and retains the original padded token IDs. V14 capture consumes every returned option sequence, with one sampled visible feature position per sequence. Thus no 128-position early exit silently discards most of the GISP token-budget sample. This aligns input construction and source sample selection; V14 still uses its own reconstruction objective and feature-position statistics, rather than pretending to execute GISP's pruning optimizer. Positive flags and labels are preserved in NPZ artifacts. Additional V14 search/verification questions are disjoint training questions after the source-builder selection; the test set never selects pruning candidates.

An exact host activation-prefix cache avoids rerunning the full decoder for every layer. After the original allocation pass, each finalized block propagates cached hidden states to the next block. Regression checks compare these cached features and probe targets against a complete model forward after modifying the upstream layer. No model checkpoint or activation cache is persisted as weights.

V14-only packed kernels in `accel/v14_w4a16.py` use runtime token counts, avoiding separate Triton compilation for every sequence length. INT4/INT8 numerical checks cover padding, odd matrix widths and multiple token counts. The original GPU1 execution backend is unchanged. Model scores still use the GISP local zero-shot lm-evaluation-harness; both `acc` and `acc_norm` are reported. The fresh BF16 control additionally checks both metrics against GISP's native evaluator on all 500 test questions.

Launcher: `cmd/stripv14_reasoning/obqa_gisp.py`. It starts a baseline lane, one V14 lane (0.2 then 0.3), and a read-only comparison watcher on GPU0. Baseline results are under `outputs/baselines/{mode}/Qwen3-4B/obqa/{run}/`; V14 results retain their method/target directories. The common five-method score table, two-metric accuracy curves, resource plots and progress JSON are in `logs/summaries/stripv14/{run}/`. Original per-layer dimension plots are retained alongside each V14 target.


## All-dataset GISP protocol contract

The default public `stripv14.data.prepare` and CLI `--calibration-protocol gisp` now use the common adapter in `stripv14/gisp_data.py`. `prepare_balanced` / `--calibration-protocol balanced` explicitly retain the historical positive-answer-only sampler. The OBQA compatibility entry delegates to the same adapter. Default seed is 0; total calibration budget is 512000 split across selected tasks, unless `--gisp-max-tokens` explicitly overrides the per-task budget. The older dedicated OBQA command still explicitly selects its 73142-token reference share. Exact budgets, source hashes and cache aliases are recorded.

| Dataset | Calibration source | Formal evaluation split | Native reported metrics |
| --- | --- | --- | --- |
| ARC-Challenge | GISP `get_arc_challenge` | test | acc, acc_norm |
| ARC-Easy | GISP `get_arc_easy` | test | acc, acc_norm |
| BoolQ | GISP `get_boolq` | validation | acc |
| HellaSwag | GISP `get_hellaswag` and its preprocessing | validation | acc, acc_norm |
| OpenBookQA | GISP `get_openbookqa` | test | acc, acc_norm |
| PIQA | GISP `get_piqa` | validation | acc, acc_norm |
| SIQA | Explicit three-option extension derived from GISP task requests; no native calibration builder exists | validation | acc |
| Winogrande | GISP `get_winogrande` with answer-type normalization | validation | acc |

The seven native source function bodies are executed unchanged against the task's cached corpus. Dataset source signatures are checked before loading. BoolQ's standalone dataset schema is bridged to the cached SuperGLUE BoolQ corpus by exposing its label as a boolean `answer`, with passage content retained. Winogrande's native builder compares `answer` against integer 1 while the cached dataset stores strings; convert this field in the builder view so the positive option is correct. The formal Winogrande evaluator retains its original string-label schema. Literal/native token IDs and answer-label tensors remain identical; the known incorrect positive flags are intentionally corrected and counted.

SIQA is not labeled native-builder parity: its extension uses corrected GISP task prompt/choice requests, every option, separate context/continuation tokenization, a 99th-percentile length estimate, token-budget sampling and padding. Its existing literal-placeholder choice-template bug is corrected and recorded in evaluation metadata. Neither exception is silently described as complete literal equivalence.

Every native builder returns all positive and negative option sequences. ARC questions can have three or five options; BoolQ/PIQA/Winogrande have two, SIQA has three, and HellaSwag/OBQA have four. Question IDs, option counts, original ordering and positive flags accompany each sequence. Calibration interleaves **whole questions** across tasks; feature/probe capture must not assume four options. Semantic comparisons normalize over each question's actual option count. Fit/selection splitting preserves complete questions and records any single-group fixture overlap. All returned option inputs are consumed. V14 still samples one visible feature position per option and uses its own DEU/action objective; this is distinct from GISP's pruning statistics.

Formal evaluation reuses GISP zero-shot task contexts, multiple-input handling, answer indexing, HFLM likelihood and `task.process_results`. It validates resolved nonempty choices and gold indices, catches missing BoolQ passages and unresolved SIQA templates, records exact sample count/split/task-YAML hash and retains every metric the task actually reports. `acc_norm` is not fabricated for tasks that only report `acc`. Choosing a primary display metric is a project presentation policy, not a claim that GISP requires that metric.

The public `mlp_baselines.py` now defaults to `--evaluation-protocol gisp` for all eight tasks, writes each fresh run separately and shares the V14 evaluator. The old answer-letter path requires explicit `--evaluation-protocol legacy_answer_letter`. No historical metric or prediction is overwritten or silently relabeled as compatible.

Validation artifacts are in `logs/verification/stripv14/gisp_all_datasets/`: `dataset_protocol_audit.csv` summarizes every dataset; its JSON records native source/correction provenance; `evaluation_examples.json` shows actual input contexts and continuations. The audit compares every official evaluation request and gold label against a separately instantiated GISP task, validates all training labels/choice counts, checks native calibration tensors and separately compares model scoring on two official examples per task. This does **not** claim to have rerun a pretrained model on every official example. SIQA uses its documented rendering correction in the reference comparison.

[Revision index](revision_index.md) · [Previous](ver14.9.md)

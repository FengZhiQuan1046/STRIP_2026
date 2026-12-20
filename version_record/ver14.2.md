# STRIPv14.2: Joint progressive structural Attention and MLP

## Identity and objective

V14.2 jointly chooses executable Attention and MLP dimensions, one decoder layer at a time. Its algorithm identifier is `joint_progressive_block_reconstruction_v2`. This document describes the preserved implementation for campaign `v14_qwen3_joint_progressive_gisp_20261218_0155` and is self-contained. The decimal version label is retrospective; original experiment IDs remain unchanged.

The default backbone for discussion is `Qwen/Qwen3-4B`; the historical campaign also included Qwen3-8B and Qwen3-14B. All retained projection weights are BF16. The method physically reduces Q/K score width, V/O value width, and MLP intermediate width while preserving residual width and head counts. It produces one shared model per storage target from a mixture of task calibration data, rather than separate masks for each dataset.

**Attention and MLP do not receive fixed pruning percentages.** First allocate saved bytes across layers using a sensitivity heuristic. Within a layer, enumerate QK/VO width pairs, derive the MLP width that closes that candidate's byte budget, and choose by actual complete-block reconstruction error. There is no separate quota requiring deletion of a specified fraction of source SVD components.

## Notation and original forward

Let $L$ be the number of decoder layers, $d$ the residual hidden width, $p_\ell$ the original per-head width, and $H_{q,\ell},H_{kv,\ell}$ the query/KV-head counts. The GQA group size is $H_{q,\ell}/H_{kv,\ell}$. Read head counts from actual projection dimensions and `head_dim`; do not assume $H_qp=d$.

For residual input $h$, write an original decoder block as

$$
u=h+A_\ell(N_{1,\ell}(h)),\qquad
F_\ell(h)=u+M_\ell(N_{2,\ell}(u)).
$$

For MLP input $x=N_{2,\ell}(u)$ and original intermediate width $m_\ell$,

$$
z_j(x)=\operatorname{SiLU}((G_\ell x)_j+b_{G,\ell j})
((U_\ell x)_j+b_{U,\ell j}),
\qquad M_\ell(x)=D_\ell z(x)+b_{D,\ell}.
$$

Here $G_\ell,U_\ell\in\mathbb R^{m_\ell\times d}$ and $D_\ell\in\mathbb R^{d\times m_\ell}$. Missing biases are zero. Attention calibration inputs are denoted $a_t$, and normalized feature weights $w_t$ sum to one.

## Whole-model storage constraint

For original registered tensor bytes $B_0$ and requested saving $r\in\{0.20,0.30,0.40,0.50\}$,

$$
B_{\mathrm{target}}=\lfloor(1-r)B_0\rfloor,\qquad
r_{\mathrm{actual}}=1-B_{\mathrm{student}}/B_0.
$$

Require $B_{\mathrm{student}}\le B_{\mathrm{target}}$ and $r_{\mathrm{actual}}\le r+0.005$. Count actual registered physical storage, deduplicating shared tensors and including projection weights, biases, Q/K norms, and retained RoPE indices. Calibration data, temporary decompositions, and reconstruction workspaces are outside deployed storage. This target does not constrain serialized checkpoint headers or allocator reservations.

Load fresh frozen BF16 weights for each saving target. Embeddings, LM head, residual dimensions, and nonedited normalization modules retain their original form. Reject a target below the fixed-storage bound, beyond estimated structural capacity, without a locally feasible candidate, or outside the measured final byte tolerance.

## Calibration and data separation

Use the training splits of ARC Challenge, ARC Easy, BoolQ, HellaSwag, OpenBookQA, PIQA, SIQA, and Winogrande. Seed 25252 determines a separate permutation of each task's original training indices. Assign disjoint roles per task:

| Role | Questions per task | Purpose |
| --- | ---: | --- |
| Guide | 16 | Features, local candidate search, reconstruction fits |
| Search | 64 | Original-teacher comparison after compression |
| Verify | 32 | Separate original-teacher comparison after compression |

Guide inputs concatenate zero-shot context with the **correct answer continuation only**, tokenize without added special tokens, and retain the final 256 tokens. Round-robin interleave the eight tasks, giving 128 guide sequences. This historical sampler is not the later GISP all-option/token-budget calibration bridge, despite the campaign name containing `gisp`.

Capture up to 128 visible feature positions per layer. With the default guide size, use one deterministic position per sequence: visible index $(2654435761e+104729)\bmod n_{\mathrm{visible}}$ for sequence index $e$. The multiple-position sampler also considers format-token flags; these do not add a format-association factor to the ranking formula. Record normalized weights, Attention inputs, pre-O vectors, RoPE values, gated MLP activations, and block/Attention outputs.

Capture 16 complete guide block probes by default. Use their first half for O/Down residual fitting and their second half for candidate selection: normally eight fit and eight selection examples, spanning two round-robin task cycles. These are complete guide sequences, not complete groups of all answer options. Feature collection can include both halves, so the selection half is held out from residual fitting, not from every calibration statistic. With fewer than two probes, the historical fallback can share a probe; do not call that fixture disjoint.

## 1. Estimate each layer's compression capacity and sensitivity

For layer $\ell$, define editable bytes

$$
A_\ell=B(A_\ell^{\mathrm{module}})+B(M_\ell^{\mathrm{module}}).
$$

Here $B(\cdot)$ measures registered tensor storage; the symbol $A_\ell^{\mathrm{module}}$ refers to the Attention module. Let $p_{\min,\ell}$ be the smallest allowed Attention width and $m_{\min,\ell}=\max(1,\lceil0.25m_\ell\rceil)$. Define saved bytes per MLP channel, $b_\ell$, from the matching Gate/Up rows, their biases, and Down column. For a bias-free BF16 MLP, $b_\ell=6d$.

The initial capacity estimate is

$$
C_\ell=2d(H_{q,\ell}+H_{kv,\ell})(p_\ell-p_{\min,\ell})s_w
+(m_\ell-m_{\min,\ell})b_\ell,
$$

where $s_w=2$ bytes for BF16. The Attention term estimates projection-weight capacity; it does not exactly model every bias, norm, or coordinate-buffer increment. Actual candidates are always measured, so this capacity heuristic alone does not prove discrete byte feasibility.

From the original-model guide pass, compute each MLP channel's contribution energy

$$
e_{\ell j}=\sum_t w_tz_{\ell j}(x_t)^2\|D_\ell[:,j]\|_2^2.
$$

Let $\mathcal L_\ell$ contain the lowest-energy $\max(1,\lfloor0.3m_\ell\rfloor)$ channels. Let $v_\ell$ be the mean of squared original block outputs, averaged over elements and then guide probes. Define

$$
\eta_\ell=\max\!\left(10^{-12},
\frac{\sum_{j\in\mathcal L_\ell}e_{\ell j}}{d\,v_\ell+10^{-30}}\right),
$$

$$
\omega_\ell=A_\ell\operatorname{clip}_{[0.5,2]}
\sqrt{\frac{\operatorname{median}(\eta)}{\eta_\ell}}.
$$

The implementation takes the sorted middle element for the median. More editable bytes and lower estimated sensitivity increase a layer's allocation weight. These weights are fixed from the initial pass. They are not a Hessian, measured end-to-end task loss, or globally optimal allocation.

## 2. Allocate the current layer's saved bytes

Process layers in order. Before layer $\ell$, all previous blocks are committed, while this block and the suffix remain original. Recapture this layer's guide inputs through the compressed prefix, so its reference block observes the student's actual upstream drift.

Let $R_\ell=\max(0,B_{\mathrm{current}}-B_{\mathrm{target}})$ be remaining required savings. Assign

$$
s_\ell=\left\lceil\max\!\left(
0,\min\!\left(C_\ell,R_\ell\frac{\omega_\ell}{\sum_{j\ge\ell}\omega_j}\right),
R_\ell-\sum_{j>\ell}C_j
\right)\right\rceil.
$$

The last term reserves future-layer capacity instead of postponing an impossible saving. Let $B_\ell=A_\ell$ for the still-original current Attention/MLP and set local byte limit $T_\ell=B_\ell-s_\ell$.

This determines **how much the current block must save**, without deciding how that saving is split between Attention and MLP. Recompute $R_\ell$ after every committed layer using actual model bytes. An infeasible local search fails explicitly.

## 3. Enumerate Attention widths and derive MLP width

For ordinary original width 128, default score/value candidates are $\{128,112,96,80,64,48,32\}$. More generally, include the full width, legal minimum, and alignment-16 steps between them; the helper clamps the minimum/alignment for small heads. Enumerate every pair $(r_q,r_v)$, independently by default. The optional coupled setting restricts the search to $r_q=r_v$. There is no later-style five-width cap in this snapshot.

Compile an actual candidate Attention module $A'_{\ell,r_q,r_v}$ as specified below and measure its bytes. The MLP channel removal required to meet the same local limit is

$$
k_{\mathrm{remove}}=
\left\lceil\frac{\max(0,B(A'_{\ell,r_q,r_v})+B(M_\ell)-T_\ell)}{b_\ell}\right\rceil,
\qquad m'_\ell=m_\ell-k_{\mathrm{remove}}.
$$

Reject widths requiring $m'_\ell<m_{\min,\ell}$. Rank channels by decreasing $e_{\ell j}$ using the refreshed current-layer guide, and keep its top $m'_\ell$ channels. Apply the identical membership to Gate/Up rows, corresponding biases, and Down columns.

Construct the actual complete block and accept its byte match only when

$$
0\le T_\ell-B(A'_{\ell,r_q,r_v})-B(M'_\ell)<b_\ell.
$$

Thus candidates must be within one removable MLP channel of the same local budget. An Attention candidate that oversaves by a whole channel or more can be rejected even with a full-width MLP. The historical `width_alignment=128` setting does not force extra MLP deletion in this joint path; the required count is calculated channel by channel.

For example, if a block must save 100 units, one feasible width pair might save 30 in Attention and 70 in MLP, while another saves 60 and 40. Actual block error decides between matched-byte candidates. Those numbers illustrate allocation only, not experiment results. Each layer can choose a different split.

## 4. Compile each Attention candidate

### Full source matrices and Q/K rotary coordinates

All source SVD component masks are full in this joint method. The compiler can compute head-local SVDs for basis construction, but it does not run the earlier global source-DEU deletion quota. Original head-local matrices remain available when choosing executable dimensions.

For Q/K coordinate $c$, accumulate

$$
E_c=\sum_{W\in\{Q\text{ head blocks},K\text{ head blocks}\}}
\sum_t w_t((Wa_t)_c)^2.
$$

Rank original split-half RoPE pairs $(c,c+p_\ell/2)$ by $E_c+E_{c+p_\ell/2}$. Retain the largest $r_q/2$ pairs, sort their original indices, and form coordinate set $J$ as the first-half coordinates followed by their partners. Slice Q/K output rows and biases by $J$. RoPE selects the same original cosine/sine entries; no new frequency grid is generated from the smaller width.

For models with Q/K normalization, compensate for the changed RMS denominator. At retained coordinate $c$, let $t_{t,h,c}$ be the original normalized output and let $u_{t,h,c}$ be the selected raw output divided by its new-width RMS. Fit a shared gain

$$
\gamma_c^{\mathrm{fit}}=
\frac{\sum_{t,h}w_tu_{t,h,c}t_{t,h,c}}
{\max(\sum_{t,h}w_tu_{t,h,c}^2,10^{-20})}.
$$

The snapshot sets $\gamma'_c=\gamma_c\operatorname{clip}_{[0.5,2]}(\gamma_c^{\mathrm{fit}}/\max(\gamma_c,10^{-12}))$. This records the historical denominator convention, including its behavior for very small or negative gains; do not substitute a later signed-gain correction when reproducing this run.

### Output-aware V/O subspace

For KV group $g$, form

$$
C_g=\sum_t w_t(V_ga_t)(V_ga_t)^T,
\qquad A_g=\sum_{h:\,\mathrm{group}(h)=g}O_h^TO_h.
$$

Choose $P_g\in\mathbb R^{p_\ell\times r_v}$ as the leading orthonormal eigenvectors of the symmetrized $C_gA_gC_g$. At full value width use identity. Fold the basis into weights and V bias:

$$
V'_g=P_g^TV_g,\qquad O'_h=O_hP_{\mathrm{group}(h)},\qquad b'_{V,g}=P_g^Tb_{V,g}.
$$

The same basis is shared by all query heads of a KV group. O's output bias remains unchanged. The joint loop uses this `weighted` value policy; it does not compare two value-policy branches for every width pair. Decompositions are cached within a layer across candidate widths.

### Executable forward and shapes

| Projection | Original shape | Candidate shape |
| --- | --- | --- |
| Q | $[H_qp,d]$ | $[H_qr_q,d]$ |
| K | $[H_{kv}p,d]$ | $[H_{kv}r_q,d]$ |
| V | $[H_{kv}p,d]$ | $[H_{kv}r_v,d]$ |
| O | $[d,H_qp]$ | $[d,H_qr_v]$ |

Normalize and apply retained-frequency RoPE to Q/K, then compute one causal Attention map per query head with the original scaling $\alpha$:

$$
A'_h=\operatorname{softmax}(\alpha Q'_h(X)K'_{\mathrm{group}(h)}(X)^T+\mathrm{mask}),
\qquad Y'=\operatorname{Concat}_h(A'_hV'_{\mathrm{group}(h)}(X))(O')^T+b_O.
$$

Sequence activations are rows in this expression. Preserve GQA mapping, padding, causal masks, and applicable sliding windows. The value basis is absorbed into V/O, and O returns the original residual width.

By default, fit a scalar temperature correction on sampled causal QK pairs within the same guide sequence. For original/candidate unscaled score arrays $S_T,S_S$ after normalization and RoPE,

$$
\beta=\operatorname{clip}_{[0.5,2]}
\frac{\langle S_S,S_T\rangle}{\max(\|S_S\|_F^2,10^{-30})}.
$$

Fold this gain into Q normalization weights, or Q projection weights/bias if normalization is absent. Keep the original scaling $\alpha$.

## 5. Score complete blocks at matched bytes

For each feasible width pair and its derived MLP membership, run the complete candidate block on the selection probes and calculate

$$
\mathcal E_\ell(a)=\frac1{|\mathcal P_{\mathrm{select}}|}
\sum_{x\in\mathcal P_{\mathrm{select}}}
\frac{\|F_{\ell,a}(x)-F_{\ell,\mathrm{ref}}(x)\|_F^2}
{\max(\|F_{\ell,\mathrm{ref}}(x)\|_F^2,10^{-30})}.
$$

The reference is the original current block on the already compressed prefix. It includes residual connections and the original current MLP, so the criterion directly measures the combined Attention/MLP perturbation. The unchanged suffix and LM head are not executed for local ranking.

Reject nonfinite or byte-infeasible candidates. Retain the three lowest-error unrefitted candidates for optional correction. Equal errors follow encounter order; saved bytes are a feasibility condition, not an extra ranking reward. This is a progressive local search, not exhaustive optimization over all layer configurations.

## 6. Compare O and Down residual corrections

For each of the three finalists, retain the unrefitted version and test O-only, Down-only, and O-plus-Down residual corrections. Deep-copy the Attention candidate before a fit. Down-related combinations are skipped if `refit_down` is disabled; the historical joint path still considers O-only fitting. The legacy `coupled_refinement` flag does not control this joint candidate-refinement loop.

Use only the first half of complete guide probes for the ridge solves. Uniformly sample token positions from these probe tensors, up to the configured feature-position budget distributed across fit examples. Fit calculations use FP32 and cast final weights back to BF16. Select among corrected and uncorrected candidates using the separate selection half and the same $\mathcal E_\ell$.

### O correction

Let $X_O$ contain the candidate pre-O attended vectors, $Y_A$ the reference Attention outputs on the same block inputs, and $O_0$ the compiled O matrix. Set

$$
R_O=Y_A-X_OO_0^T-b_O,\qquad
\Delta_O=X_O^T(X_OX_O^T+\lambda_OI)^{-1}R_O,
\qquad O\leftarrow O_0+\Delta_O^T.
$$

Here $\lambda_O=10^{-4}\max(\operatorname{mean}\operatorname{diag}(X_OX_O^T),10^{-12})$. The target is reference Attention output, before addition of the residual stream. This changes O weights without changing its dimensions or byte count.

### Down correction through the candidate Attention

Run the current candidate block and capture retained gated features $Z$ and the candidate post-Attention residual $u_a$, before its second normalization. For reference complete-block output $Y_F$, define the desired MLP output $Y_M=Y_F-u_a$. With sliced Down matrix $D_0$,

$$
R_D=Y_M-ZD_0^T-b_D,\qquad
\Delta_D=Z^T(ZZ^T+\lambda_DI)^{-1}R_D,
\qquad D\leftarrow D_0+\Delta_D^T,
$$

where $\lambda_D=10^{-4}\max(\operatorname{mean}\operatorname{diag}(ZZ^T),10^{-12})$. This fits a **residual correction around sliced Down weights** and can compensate for candidate Attention drift as well as channel deletion. It does not replace Down with a zero-centered fit to the original isolated MLP output.

In the combined candidate, fit O first, then recapture features for the Down correction. Down correction is considered only when MLP width actually decreases. Fits preserve biases and parameter shapes. A nonfinite ridge solution raises an error in this historical path.

## 7. Commit and continue

Choose the finite byte-feasible corrected or uncorrected candidate with the smallest selection block error. Commit its Attention and MLP together before recapturing inputs for the next layer. Record widths, retained channels, O/Down fit choices, desired/actual saved bytes, all unrefitted candidate errors, best unrefitted error, and chosen error.

Mark local quality accepted when chosen relative block error is at most 0.05. A finite candidate above that threshold can still be committed, with quality failure retained. The path has no additional 25% maximum Attention-pruning bound or model-wide protected-Attention budget. Those later constraints must not be read into its historical results.

The metadata field `source_deus` counts removed **executable dimensions** in this method: Q/K contribute $H_q(p-r_q)$ and $H_{kv}(p-r_q)$, and V/O contribute $H_{kv}(p-r_v)$ and $H_q(p-r_v)$. `source_deu_masks` is empty. These counters do not establish a second source-SVD truncation step. Its `after_attention` summary is also derived after joint compression by substituting original MLP bytes; there is no separately executed all-Attention-first student in this method.

## Final quality checks and official evaluation

After all layers are committed, assert actual whole-model bytes and the 0.005 oversaving tolerance. Compare final student and original teacher on the separate training-side search and verify roles. For each role, require macro task accuracy drop at most 0.01 and mean task teacher-to-student KL at most 0.02. KL is computed from softmax of the evaluator's returned option-score vectors, which can follow a task's length-normalized primary-score convention. It must not be universally reinterpreted as raw-continuation KL.

These final KL checks do not rank local width candidates. Overall quality acceptance requires local checks and both post-compression roles to pass; skipped checks are not verified quality. Storage success and quality failure can coexist.

Evaluate untouched official splits using zero-shot answer-continuation scoring through the local GISP harness. Preserve native `acc` and available `acc_norm`, predictions, sample counts, and protocol identity. ARC Challenge, ARC Easy, and OpenBookQA use test; BoolQ, HellaSwag, PIQA, SIQA, and Winogrande use validation. The historical evaluator explicitly renders SIQA `answerA/B/C`. Later calibration and dataset-audit revisions require their own provenance.

## Complete algorithm

1. Load fresh frozen BF16 weights and set the whole-model byte target.
2. Prepare disjoint training roles; capture original-model allocation features.
3. Estimate per-layer structural capacities and sensitivity-weighted allocation priorities.
4. At each layer, refresh inputs under the committed compressed prefix and allocate remaining required bytes.
5. Enumerate independent legal QK/VO width pairs; compile actual Attention modules.
6. For each pair, derive the exact MLP deletion count, keep its highest-energy channels, and check actual bytes.
7. Score complete unrefitted blocks; retain three finalists.
8. Fit O/Down correction variants on fit probes and compare on selection probes.
9. Commit the best Attention and MLP together; continue to the next layer.
10. Check final storage, evaluate training-side quality, then run official evaluation and resource measurements.

## Historical defaults and execution limits

| Setting | Historical default or behavior |
| --- | --- |
| Algorithm | `joint_progressive_block_reconstruction_v2` |
| Whole-model saving targets / tolerance | 0.20, 0.30, 0.40, 0.50 / 0.005 |
| Seed | 25252 |
| Guide/search/verify questions per task | 16 / 64 / 32 |
| Guide length / feature positions per layer | Last 256 tokens / up to 128 |
| Complete block probes | 16; first half fit, second half selection |
| Attention minimum / preferred alignment | 32 / 16, clamped for small heads |
| QK and VO widths | Independent; full width included |
| Minimum MLP fraction | 0.25 |
| MLP count granularity in joint search | One channel |
| Unrefitted finalists / correction variants per finalist | 3 / O-only, Down-only, both |
| Ridge coefficient / temperature gain interval | $10^{-4}$ times Gram scale / [0.5, 2] |
| Local relative error threshold | 0.05 |
| Final macro accuracy drop / mean KL limits | 0.01 / 0.02 |
| Source-DEU deletion quota | None in the joint path |
| Require fused Attention backend | Disabled by default |

The joint path always refreshes the current layer and performs its own correction loop; legacy `refresh_calibration` and `coupled_refinement` switches do not disable those steps. `min_deu_rank` and preferred MLP `width_alignment` remain compatibility settings but do not impose a source quota or 128-channel rounding here.

Deployment contains smaller dense BF16 weights, folded V/O bases, and original RoPE coordinate metadata. Dynamic KV caches use actual layer widths; generic StaticCache allocation is rejected. CUDA dispatch records Flash/Efficient/math SDPA behavior; strict fused mode rejects unsupported combinations. Compression and fitted reconstruction do not guarantee faster inference or higher held-out accuracy.

The historical campaign used two concurrent GPU0 groups: 0.2 then 0.3, and 0.4 then 0.5. Both groups completed each model size before advancing from 4B to 8B and then 14B. Imported baseline metrics were read without rerunning their official splits. Different contention and compilation conditions limit timing comparisons. Expanding this specification creates no new experimental result; missing, stopped, or failed runs remain missing.

## Preserved implementation evidence

These links provide code provenance; understanding the method does not require another Markdown record:

- [Historical joint allocator, search, and residual fits](../logs/launches/stripv14/v14_qwen3_joint_progressive_gisp_20261218_0155/source_snapshot/stripv14/progressive.py).
- [Attention compilation and original-frequency coordinate handling](../logs/launches/stripv14/v14_qwen3_joint_progressive_gisp_20261218_0155/source_snapshot/stripv14/allocation.py).
- [Settings and joint dispatch](../logs/launches/stripv14/v14_qwen3_joint_progressive_gisp_20261218_0155/source_snapshot/stripv14/runtime.py).
- [Training-role construction](../logs/launches/stripv14/v14_qwen3_joint_progressive_gisp_20261218_0155/source_snapshot/stripv14/data.py) and [feature/probe capture](../logs/launches/stripv14/v14_qwen3_joint_progressive_gisp_20261218_0155/source_snapshot/stripv14/calibration.py).
- [Reduced Attention and MLP forwards](../logs/launches/stripv14/v14_qwen3_joint_progressive_gisp_20261218_0155/source_snapshot/stripv14/layers.py), [post-compression quality checks](../logs/launches/stripv14/v14_qwen3_joint_progressive_gisp_20261218_0155/source_snapshot/stripv14/evaluation.py), and [historical CLI](../logs/launches/stripv14/v14_qwen3_joint_progressive_gisp_20261218_0155/source_snapshot/run_stripv14.py).
- [Campaign manifest](../logs/launches/stripv14/v14_qwen3_joint_progressive_gisp_20261218_0155/manifest.json).

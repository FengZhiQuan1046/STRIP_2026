# STRIPv14.1: Attention-first structural whole-model compression

## Identity and scope

V14.1 is the initial Attention-first structural V14 method. This document gives its complete procedure without requiring another version document. It describes the preserved source snapshot for run `v14_qwen3_history_20261218_010407`. The decimal label is retrospective; historical experiment IDs remain unchanged. The backbone used for explanation is `Qwen/Qwen3-4B`; the historical launch also included Qwen3-8B and Qwen3-14B.

The method compresses all Attention layers first, then removes MLP intermediate channels to close the remaining whole-model storage gap. Attention compression first deletes selected singular components from head-local source matrices, then compiles smaller dense Q/K/V/O projections. MLP compression removes matching Gate/Up rows and Down columns. All deployed projection weights remain BF16; residual width, embeddings, and the LM-head interface remain fixed. There is no low-bit branch or optimizer training.

The later joint Attention/MLP width search, INT4 hybrid, protected-Attention budget, all-option GISP calibration, and incremental teacher-KL candidate objective are separate revisions. They are not part of V14.1.

## Notation and exact storage target

Let $d$ be residual width, $p$ original per-head width, $H_q$ query-head count, $H_{kv}$ KV-head count, and $g=H_q/H_{kv}$ the GQA group size. Infer head counts from actual projection shapes and `head_dim`; do not assume $H_qp=d$. For an MLP of intermediate width $m_\ell$,

$$
z_j(x)=\operatorname{SiLU}((Gx)_j+b_{G,j})((Ux)_j+b_{U,j}),
\qquad M(x)=Dz(x)+b_D.
$$

Here $x$ is the normalized MLP input, $G,U\in\mathbb R^{m_\ell\times d}$, and $D\in\mathbb R^{d\times m_\ell}$. Missing biases are zero. Write $a_t$ for a sampled normalized Attention input and $h_{q,t}$ for query head $q$'s attended value vector immediately before O.

For original registered tensor bytes $B_0$ and requested whole-model saving $r\in\{0.20,0.30,0.40,0.50\}$, define

$$
B_{\mathrm{target}}=\lfloor(1-r)B_0\rfloor,
\qquad r_{\mathrm{actual}}=1-B_{\mathrm{student}}/B_0.
$$

Require $B_{\mathrm{student}}\le B_{\mathrm{target}}$ and $r_{\mathrm{actual}}\le r+0.005$. Measure physical registered tensor storage, deduplicating shared storage and including weights, biases, norms, and coordinate buffers. Exclude temporary calibration tensors, SVD workspaces, and CPU source backups. This is tensor-storage accounting, not a serialized checkpoint file-size constraint.

Start every target from a fresh frozen BF16 model. Reject a target below the noneditable-storage bound, a source-DEU quota beyond rank capacity, an MLP allocation beyond its legal removable capacity, or a final byte mismatch. The nominal percentage is a whole-model saving target. The separate source-DEU quota below reuses that number but counts singular components, not bytes.

## Training roles and feature capture

Use training examples from ARC Challenge, ARC Easy, BoolQ, HellaSwag, OpenBookQA, PIQA, SIQA, and Winogrande. With seed 25252, independently permute each task's original training indices and assign disjoint question sets:

| Role | Questions per task | Use |
| --- | ---: | --- |
| Guide | 16 | Feature collection, local reconstruction, candidate choice |
| Search | 64 | Post-compression teacher comparison |
| Verify | 32 | Separate post-compression teacher comparison |

For each guide question, concatenate its zero-shot task context with the **correct answer continuation only**. Encode without added special tokens and retain the last 256 tokens. Interleave tasks round-robin to form 128 guide sequences across eight tasks. This historical sampler does not consume all positive and negative answer options under a token budget.

Capture up to 128 visible feature positions per layer. With the default 128 guide sequences, select one deterministic visible position from each sequence: for example index $e$, use visible index $(2654435761e+104729)\bmod n_{\mathrm{visible}}$. When multiple positions are requested, the historical sampler also uses format-token flags. Normalize sample weights $w_t$ to sum to one. No additional format-association multiplier appears in the component scores below.

Record Attention inputs, pre-O head vectors, original RoPE cosine/sine values, MLP inputs, gated activations, MLP outputs, example IDs, and positions. Also capture up to eight complete guide block inputs/outputs as local probes. Local probes and guide features can overlap. The disjointness guarantee is between guide/search/verify questions, not a later fit/selection split within guide probes.

## 1. Score and select head-local source DEUs

Q/K/V head blocks contain that head's output rows. An O head block contains the input columns corresponding to one query head. For each block $b$, compute an FP32 SVD:

$$
W_b=L_b\Sigma_bR_b^T
=\sum_{i=1}^{\rho_b}\sigma_{b,i}l_{b,i}r_{b,i}^T.
$$

Each rank-one term is a Detector-Effector Unit (DEU): $r_{b,i}$ detects an input direction and $l_{b,i}$ determines an output direction. Its activation-dependent energy is

$$
E_{b,i}=\sum_t w_t(\sigma_{b,i}r_{b,i}^T\xi_{b,t})^2,
$$

where $\xi_{b,t}=a_t$ for Q/K/V and $\xi_{b,t}=h_{q,t}$ for O head $q$. For V group $k$, weight this energy by the effect through all associated O blocks:

$$
E_{V_k,i}\leftarrow E_{V_k,i}
\sum_{q:\,\mathrm{group}(q)=k}\|O_q l_{V_k,i}\|_2^2.
$$

Normalize separately within each head-local projection block:

$$
s_{b,i}=\frac{E_{b,i}}{\max(\sum_jE_{b,j},10^{-30})}.
$$

These are contribution proxies. Individual scores do not fully model Q/K normalization, softmax, or downstream nonlinear interactions.

Across all Attention blocks and layers, request

$$
N_{\mathrm{delete}}=\operatorname{round}\!\left(r\sum_b\rho_b\right).
$$

Sort component scores increasingly and delete the lowest-scoring eligible components. A block must retain at least $\max(1,\min(16,\lfloor\rho_b/2\rfloor))$ components. Ties use block/component order. Reject an infeasible quota. Save the retained index set $K_b$ and per-projection counts, then reconstruct

$$
\bar W_b=\sum_{i\in K_b}\sigma_{b,i}l_{b,i}r_{b,i}^T.
$$

These masks come from the initial original-model guide pass and remain fixed during compilation and refinement. A 20% source-DEU deletion quota does not guarantee 20% Attention or model storage reduction.

## 2. Choose executable Attention widths

Visit Attention modules in layer order, refreshing inputs under the already committed compressed prefix. Within a layer, average retained component counts over its Q/K blocks and over its V/O blocks. Round each average up to a legal width: normally a multiple of 16, at least 32, and at most the original width $p$. The implementation clamps the alignment and minimum to legal even values for small heads.

By default, score and value widths are **coupled**: average retained counts across all Q/K/V/O blocks and use one rounded width $r_q=r_v$. The optional independent-value setting computes the two rounded averages separately. Head counts and GQA group membership remain fixed.

### Q/K coordinates and RoPE

For original coordinate $c$, accumulate masked Q/K output energy:

$$
e_c=\sum_{b\in Q\cup K}\sum_t w_t((\bar W_ba_t)_c)^2.
$$

Under split-half RoPE, coordinates $c$ and $c+p/2$ form a pair. Rank pairs by $e_c+e_{c+p/2}$ and keep the largest $r_q/2$. Sort retained original pair indices, then list first-half coordinates followed by their second-half partners to form $J$. Compile

$$
Q'_q=\bar Q_q[J,:],\qquad K'_k=\bar K_k[J,:].
$$

Slice Q/K biases and normalization gains by the same coordinates. Normalization operates at the smaller width; this historical version has no extra fitted correction for its changed denominator. Select RoPE cosine/sine entries using $J$ from the original frequency grid. Do not regenerate frequencies from the smaller width.

### V/O subspaces

For each KV group $k$, choose an orthonormal basis $P_k\in\mathbb R^{p\times r_v}$ and fold it into both projections:

$$
V'_k=P_k^T\bar V_k,
\qquad O'_q=\bar O_qP_{\mathrm{group}(q)}.
$$

Project V bias with $P_k^T$ and retain O output bias. Associated query heads share the same basis. Compare two policies with identical source masks and executable widths:

- At full value width, use the identity basis.
- If retained V rank is at most $r_v$, use retained V left singular vectors and fill unused columns from the remaining original singular-vector indices.
- Otherwise, the `source` policy takes the first $r_v$ retained V left singular vectors in original SVD index order. The `weighted` policy takes the leading eigenvectors of the symmetrized matrix $C_kA_kC_k$, where

$$
C_k=\sum_t w_t(\bar V_ka_t)(\bar V_ka_t)^T,
\qquad
A_k=\sum_{q:\,\mathrm{group}(q)=k}\bar O_q^T\bar O_q.
$$

The covariance construction is an output-aware proposal heuristic. Execute both compiled candidates through the complete decoder block, including residual paths and MLP, and retain the lower-error finite candidate.

### Shapes, forward, and temperature

| Projection | Original shape | Compiled shape |
| --- | --- | --- |
| Q | $[H_qp,d]$ | $[H_qr_q,d]$ |
| K | $[H_{kv}p,d]$ | $[H_{kv}r_q,d]$ |
| V | $[H_{kv}p,d]$ | $[H_{kv}r_v,d]$ |
| O | $[d,H_qp]$ | $[d,H_qr_v]$ |

For sequence-row activations, compute normalized, retained-frequency-rotated Q/K and then

$$
A'_q=\operatorname{softmax}\!\left(\alpha Q'_q(X)K'_{\mathrm{group}(q)}(X)^T+\mathrm{mask}\right),
$$

$$
Y'=\operatorname{Concat}_q(A'_qV'_{\mathrm{group}(q)}(X))(O')^T+b_O.
$$

Here $Q'_q(X)$ and $K'_k(X)$ include the stated normalization and RoPE, and $\alpha$ is the original module's scaling. Preserve causal, padding, and applicable sliding-window masks. O still returns the original residual width. SVD and value-basis factors are folded into the stored dense matrices.

By default, fit a scalar temperature gain from sampled causal query/key pairs within the same guide example. For original and compiled unscaled QK dot products $S_T,S_S$ after normalization and RoPE, set

$$
\beta=\operatorname{clip}_{[0.5,2]}
\frac{\langle S_S,S_T\rangle}{\max(\|S_S\|_F^2,10^{-30})}.
$$

Fold $\beta$ into the Q normalization gain, or into Q weights and bias if that gain is absent, while retaining $\alpha$.

## 3. Allocate MLP deletion after Attention

After compiling **all Attention layers**, measure bytes $B_A$. Request additional MLP savings $\Delta B_M=\max(0,B_A-B_{\mathrm{target}})$ and capture a fresh guide pass through this Attention-compressed model.

For channel $j$ in layer $\ell$, compute

$$
e_{\ell j}=\sum_t w_tz_{\ell j}(x_t)^2\|D_\ell[:,j]\|_2^2,
\qquad q_{\ell j}=\frac{e_{\ell j}}
{\max(\sum_t w_t\|M_\ell(x_t)\|_2^2,10^{-30})}.
$$

The numerator measures individual channel contribution energy, not exact joint deletion error: channels can reinforce or cancel one another. This MLP ranking uses actual gated-channel activations, without a second MLP source-SVD quota.

A removable channel includes its Gate/Up rows, associated biases if present, and Down column. A bias-free BF16 channel saves $b_\ell=6d$ bytes. Use actual shapes, dtypes, and biases for the general count. Preserve at least $\lceil0.25m_\ell\rceil$ channels in each layer.

Sort each layer's channels by increasing $q_{\ell j}$. Offer its next lowest-risk bundle, normally 128 channels, to a global min-heap with priority

$$
\mathrm{priority}(\ell,\mathcal B)
=\frac{\sum_{j\in\mathcal B}q_{\ell j}}{|\mathcal B|b_\ell}.
$$

Remove the cheapest offered bundle and offer the next from that layer. Near the byte boundary, shorten a bundle to the necessary $\lceil\Delta B_{\mathrm{remaining}}/b_\ell\rceil$ channels. Thus 128 is a preferred bundle size, not an unconditional final-width alignment. Reject the target if legal capacity is exhausted before the required saving is reached.

The plan fixes retained channel counts. During layerwise conversion, refresh guide activations under the committed prefix and recompute each layer's energies. At its fixed count, keep the highest-energy channels. For retained set $C_\ell$, slice

$$
G'_\ell=G_\ell[C_\ell,:],\quad U'_\ell=U_\ell[C_\ell,:],\quad
D'_{\ell,\mathrm{slice}}=D_\ell[:,C_\ell].
$$

Gate/Up biases follow the same set. The deployed MLP is

$$
M'_\ell(x)=D'_\ell[\operatorname{SiLU}(G'_\ell x+b'_{G,\ell})\odot(U'_\ell x+b'_{U,\ell})]+b_{D,\ell}.
$$

Removed channels are absent. All retained weights are BF16.

## 4. Compare sliced and ridge-reconstructed Down

For each reduced MLP, test the sliced Down candidate and, by default, a ridge-reconstructed candidate. Let $Z\in\mathbb R^{N\times |C_\ell|}$ contain retained gated activations, $Y\in\mathbb R^{N\times d}$ contain original current-MLP outputs with Down bias subtracted, and $W=\operatorname{diag}(w_t)$. Define $\widetilde Z=W^{1/2}Z$ and $\widetilde Y=W^{1/2}Y$, then solve

$$
A^*=\arg\min_A\|\widetilde ZA-\widetilde Y\|_F^2+\lambda\|A\|_F^2,
\qquad D'_{\ell,\mathrm{ridge}}=(A^*)^T.
$$

For $N\le |C_\ell|$, use $A^*=\widetilde Z^T(\widetilde Z\widetilde Z^T+\lambda I)^{-1}\widetilde Y$. Otherwise use $A^*=(\widetilde Z^T\widetilde Z+\lambda I)^{-1}\widetilde Z^T\widetilde Y$. Set $\lambda=10^{-4}\max(\operatorname{mean}\operatorname{diag}(\mathrm{Gram}),10^{-12})$ using the chosen system's Gram matrix. Compute in FP32 and cast the result back to BF16.

This historical fit solves for the complete retained Down matrix with a zero-centered penalty. It is not a residual correction around the sliced pretrained Down matrix. Compare both candidates by actual decoder-block reconstruction error, retain the lower-error finite candidate, and add the original Down bias once. Fail if no finite candidate exists.

## 5. Refine Attention through the reduced MLP

The default coupled-refinement pass revisits Attention after all MLPs are reduced. For each layer, temporarily restore its original CPU-backed Attention module to capture reference block outputs under the current compressed prefix and current reduced MLP. Compare the already committed Attention with newly compiled `weighted` and `source` candidates.

Reuse the initial source-DEU masks and executable widths. Keep the candidate with the lowest current block-output error, then release that layer's original Attention backup. This refinement changes the approximation within fixed dimensions; it is not a new joint dimension search.

## Candidate objective and quality checks

Local candidate selection minimizes mean relative block-output squared error:

$$
E_{\mathrm{block}}=\frac{1}{|\mathcal P|}\sum_{x\in\mathcal P}
\frac{\|F_{\mathrm{candidate}}(x)-F_{\mathrm{reference}}(x)\|_F^2}
{\max(\|F_{\mathrm{reference}}(x)\|_F^2,10^{-30})}.
$$

The reference is the unmodified module being replaced at that stage, executed on the current prefix. It is not necessarily the original full model. The local acceptance threshold is 0.05. Finite candidates may still be committed above this threshold, but their quality failure must remain recorded. Storage feasibility and quality acceptance are separate checks.

After the full student is constructed, compare it with the original teacher on the disjoint training-side search and verify roles. Form task distributions by softmax of the evaluator's returned option-score vectors and compute teacher-to-student KL. The inherited scorer's primary score convention can include length normalization; this diagnostic must not be universally relabeled as raw-continuation choice KL. For each role, calculate macro task accuracy and mean task KL. Require accuracy drop at most 0.01 and mean KL at most 0.02. Final quality acceptance requires both roles and local checks to pass. Skipping checks does not establish verified quality.

**V14.1 uses block reconstruction to select candidates. KL is a post-compression quality diagnostic.** Official evaluation questions never choose masks, widths, value bases, or ridge candidates.

## Complete execution order

1. Load fresh frozen BF16 weights and record original Attention, MLP, and fixed bytes.
2. Prepare disjoint training roles and capture original-model guide features.
3. Score Q/K/V/O source DEUs and apply the global component deletion quota once.
4. Compile Attention layer by layer with refreshed inputs and local VO-policy comparison.
5. Measure Attention-stage bytes and allocate remaining savings to MLP deletion.
6. Convert MLPs at planned counts, refreshing memberships and comparing sliced/ridge Down candidates.
7. Refine Attention through reduced MLPs with fixed masks and dimensions.
8. Assert final byte feasibility and tolerance; run search/verify quality checks.
9. Evaluate the final student on untouched official task splits and record predictions, metrics, dimensions, storage, timing, and memory.

The historical runner uses zero-shot answer-continuation scoring through the local GISP evaluation harness and retains available `acc`/`acc_norm`. ARC Challenge, ARC Easy, and OpenBookQA use test splits; the other five tasks use validation splits. The snapshot explicitly renders SIQA options from `answerA/B/C`. Later input audits and native all-option calibration revisions must not be assumed for this historical launch.

## Defaults and deployment limits

| Setting | Historical default |
| --- | --- |
| Whole-model saving targets / oversaving tolerance | 0.20, 0.30, 0.40, 0.50 / 0.005 |
| Seed | 25252 |
| Guide/search/verify questions per task | 16 / 64 / 32 |
| Guide sequence length | Last 256 tokens |
| Feature positions per layer / complete guide probes | Up to 128 / up to 8 |
| Minimum source-DEU rank | 16, clamped for small blocks |
| Attention width alignment / minimum | 16 / 32, clamped for small heads |
| Couple score/value dimensions | Enabled |
| MLP removal bundle / minimum retained fraction | 128 / 0.25 |
| Refresh inputs / Down ridge / temperature fit | Enabled / enabled / enabled |
| Ridge coefficient / temperature gain range | $10^{-4}$ times Gram scale / [0.5, 2] |
| Post-MLP Attention refinement | Enabled |
| Local error / macro accuracy drop / mean KL limits | 0.05 / 0.01 / 0.02 |
| Require fused Attention backend | Disabled |

Deployment uses smaller dense BF16 matrices and one Attention softmax per head. Dynamic KV caches use each layer's actual reduced widths. Generic StaticCache allocation is rejected. CUDA dispatch checks Flash/Efficient SDPA support and records math fallback; strict fused mode rejects unsupported cases. Smaller dimensions alone do not establish faster inference.

The historical launch ran three model lanes concurrently on GPU0; reused baseline timings came from different contention and compilation conditions. Preserve those conditions when interpreting comparisons. Expanding this document creates no new accuracy or speed result. Missing, stopped, and failed results remain missing.

## Historical implementation evidence

These preserved files support the method above; the description does not depend on another Markdown document:

- [Attention-first runtime and original Down fit](../logs/launches/stripv14/v14_qwen3_history_20261218_010407/source_snapshot/stripv14/runtime.py).
- [Source-DEU selection, Attention compiler, and MLP allocator](../logs/launches/stripv14/v14_qwen3_history_20261218_010407/source_snapshot/stripv14/allocation.py).
- [Training data roles](../logs/launches/stripv14/v14_qwen3_history_20261218_010407/source_snapshot/stripv14/data.py) and [feature/probe capture](../logs/launches/stripv14/v14_qwen3_history_20261218_010407/source_snapshot/stripv14/calibration.py).
- [Reduced Attention and MLP forward](../logs/launches/stripv14/v14_qwen3_history_20261218_010407/source_snapshot/stripv14/layers.py).
- [CLI and evaluation sequence](../logs/launches/stripv14/v14_qwen3_history_20261218_010407/source_snapshot/run_stripv14.py), [quality checks](../logs/launches/stripv14/v14_qwen3_history_20261218_010407/source_snapshot/stripv14/evaluation.py), and [launch manifest](../logs/launches/stripv14/v14_qwen3_history_20261218_010407/manifest.json).

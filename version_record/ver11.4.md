# v11.4: Final-only reasoning evaluation and current V11 specification

## Identity and status

Current V11; full specification copied below. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Complete progressive BF16/INT4 conversion before running the full official evaluation split once. Internal guide/search/verification checks remain. Include best-effort fallback, budget-preserving retry/redistribution, quantization clip checks and recorded failure status as described in the current specification. Retain the format-associated channel score, with larger scores proposed for INT4 first; do not silently replace it with the later V14 output-error selector. The detailed Z, D, channel-score and branch-shape definitions below are the current V11 documentation.

## Evidence

- [cmd/stripv11_reasoning/final_only_gpu1.py](../cmd/stripv11_reasoning/final_only_gpu1.py)
- [logs/launches/stripv11/final_only_20261217_034442](../logs/launches/stripv11/final_only_20261217_034442)
- [logs/summaries/stripv11/ratio_comparison/accuracy_comparison.csv](../logs/summaries/stripv11/ratio_comparison/accuracy_comparison.csv)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

## Complete current specification

# STRIPv11: SVD-guided partition into BF16 and INT4 MLP branches

## Scope and implementation

V11 compresses the frozen pretrained model's gated MLP weights. It does not prune attention, remove intermediate channels, train LoRA adapters, or execute a low-rank SVD factorization. Each MLP becomes two complete narrow MLPs: one retains original BF16 weights, and the other stores all three projections as packed INT4.

This record describes the implemented V11 path in [stripv11_runtime.py](../methods/stripv11/stripv11_runtime.py), [stripv11_select.py](../methods/stripv11/stripv11_select.py), [stripv11_budget.py](../methods/stripv11/stripv11_budget.py), and [stripv11_layers.py](../methods/stripv11/stripv11_layers.py). Later V13/V14 methods and evaluation changes must be identified separately when comparing results.

## Exact channel partition and forward

For hidden width $d$ and intermediate width $m$, write

$$
z(x)=\operatorname{SiLU}(Gx+b_G)\odot(Ux+b_U),
\qquad M(x)=Dz(x)+b_D.
$$

Here $x\in\mathbb R^d$ is the MLP input for one token; $G$ and $U$ are the Gate and Up weight matrices, and $D$ is the Down weight matrix. The symbol $\odot$ means elementwise multiplication. The vectors $b_G,b_U\in\mathbb R^m$ and $b_D\in\mathbb R^d$ are the corresponding biases; a missing bias is zero.

The vector $z(x)\in\mathbb R^m$ is the **gated intermediate activation immediately before Down projection**. It is computed from the input, rather than being a weight or an SVD component. Its $j$-th channel is the scalar

$$
z_j(x)=\operatorname{SiLU}(G[j,:]x+b_{G,j})
\left(U[j,:]x+b_{U,j}\right).
$$

For a batch with $B$ sequences and $T$ tokens per sequence, the input and intermediate activation tensors have shapes $[B,T,d]$ and $[B,T,m]$, respectively. The formula above applies independently to each token.

The original matrix shapes are Gate/Up $[m,d]$ and Down $[d,m]$. Partition intermediate channels into disjoint sets $C$ and $Q$, with $C\cup Q=\{0,\ldots,m-1\}$. Let $|Q|=k$ and $|C|=m-k$. The vectors $z_C(x)$ and $z_Q(x)$ select the corresponding entries of $z(x)$, with lengths $m-k$ and $k$.

| Branch | Gate shape | Up shape | Down shape | Precision |
| --- | --- | --- | --- | --- |
| Original-precision branch | $[m-k,d]$ | $[m-k,d]$ | $[d,m-k]$ | BF16 |
| Low-precision branch | $[k,d]$ | $[k,d]$ | $[d,k]$ | Packed INT4 |

Each branch computes its own Gate/Up product. Their outputs have the same residual width and are added. The original Down bias is added once:

$$
\widehat M(x)=D_Cz_C(x)+\widehat D_Q\left[
\operatorname{SiLU}(\widehat G_Qx+b_{G,Q})\odot(\widehat U_Qx+b_{U,Q})
\right]+b_D.
$$

Hats denote quantized/dequantized weights. The BF16 slices retain their original values; no reconstruction fit or optimizer is part of V11.

Before quantization, this partition is algebraically exact because each original channel contributes once to Down's sum. The implementation checks this reconstruction in FP32. After quantization, the INT4 branch changes both gated activations and Down weights, so exact equality to the original MLP no longer holds. The total logical channel count remains $m$, and the total logical projection-weight count remains $3dm$; storage decreases by changing precision.

## SVD components guide channel selection

V11 computes SVDs of the original Up and Down matrices for calibration:

$$
U=L_U\Sigma_UR_U^T,
\qquad D=L_D\Sigma_DR_D^T.
$$

These decompositions provide detector/effector statistics. They are not deployed as additional forward matrices.

The selector combines activation-dependent component magnitudes, format-token examples, embedding associations, enrichment against reference vocabulary tokens, and stability across calibration examples. The original Gate/nonlinearity is included when measuring Up contributions. Down contributions use actual gated intermediate activations.

A set called `protected` in the component statistics identifies the selected format-associated SVD components. **That name does not mean those components or corresponding channels are retained in BF16.** In the current V11 implementation, the resulting format association proposes the channels assigned to INT4.

For intermediate channel $j$, the Up and Down format-energy fractions are

$$
a_{U,j}=\frac{\sum_{i\in F_U}\sigma_{U,i}^2L_{U,ji}^2}
{\sum_i\sigma_{U,i}^2L_{U,ji}^2+\epsilon},
\qquad
a_{D,j}=\frac{\sum_{i\in F_D}\sigma_{D,i}^2R_{D,ji}^2}
{\sum_i\sigma_{D,i}^2R_{D,ji}^2+\epsilon}.
$$

Here $F_U$ and $F_D$ are the selected format-associated SVD component indices for Up and Down. The index $i$ identifies an SVD component, while $j$ identifies an original intermediate channel. The quantities $\sigma_{U,i}$ and $\sigma_{D,i}$ are singular values; $L_{U,ji}$ and $R_{D,ji}$ are the corresponding singular-vector coordinates. Up channels index rows of $U$, so they use left singular vectors; Down channels index columns of $D$, so they use right singular vectors. The small positive $\epsilon$ prevents division by zero.

Each fraction measures the share of that channel's weight energy associated with the selected components. A value near one indicates strong format association; it does not, by itself, measure quantization safety. Their average is

$$
a_j=\frac{a_{U,j}+a_{D,j}}{2}.
$$

The activity-weighted output-contribution statistic is based on

$$
e_j(x)=z_j(x)^2\|D[:,j]\|_2^2.
$$

The vector $D[:,j]\in\mathbb R^d$ is Down's $j$-th column. Channel $j$ contributes $D[:,j]z_j(x)$ to the MLP output, so $e_j(x)$ is exactly the squared norm of that channel's individual contribution. It is not the total output energy: contributions from different channels can reinforce or cancel one another. Here $z_j(x)$ is the original-precision activation measured during calibration, before quantizing the candidate branch.

Explicitly, the weight symbols correspond to the model's stored projection weights:

$$
G=W_{\mathrm{gate}}=\texttt{gate\_proj.weight}\in\mathbb R^{m\times d},
\qquad
U=W_{\mathrm{up}}=\texttt{up\_proj.weight}\in\mathbb R^{m\times d},
$$

$$
D=W_{\mathrm{down}}=\texttt{down\_proj.weight}
=L_D\Sigma_D R_D^T\in\mathbb R^{d\times m}.
$$

For $N$ calibration-token inputs stacked as columns of $X=[x_1,\ldots,x_N]\in\mathbb R^{d\times N}$, define the uppercase activation matrix explicitly as

$$
Z=[z(x_1),\ldots,z(x_N)]
=\operatorname{SiLU}\!\left(GX+b_G\mathbf 1_N^T\right)
\odot\left(UX+b_U\mathbf 1_N^T\right)
\in\mathbb R^{m\times N}.
$$

Thus $Z_{j,t}=z_j(x_t)$, and the output for these tokens is $Y=DZ+b_D\mathbf 1_N^T\in\mathbb R^{d\times N}$. This column-stacked notation is the transpose of the usual flattened PyTorch activation layout $[N,m]$; it describes the same computation. $Z$ contains input-dependent intermediate activations, while $D$ contains the Down projection weights. The SVD equality defines an analysis of $D$; the original forward still applies the stored Down matrix.

The implemented channel proposal score is

$$
s_j=a_j\,\mathbb E_{\mathrm{format}}[e_j(x)].
$$

Equivalently, if the $N$ columns above are the selected format-token observations, the score is

$$
s_j=a_j\left(\frac{1}{N}\sum_{t=1}^{N}Z_{j,t}^{2}\right)
\left(\sum_{r=1}^{d}D_{r,j}^{2}\right).
$$

The expectation averages over the selected format-token calibration observations. Thus $a_j$ supplies the SVD-derived format association, while the averaged $e_j(x)$ supplies the activation-dependent output magnitude.

Channels with larger scores are proposed for INT4 first. If format evidence has no supported signal, the selector explicitly falls back to overall output-contribution magnitude. This fallback is recorded; it is not evidence of semantic or format specialization.

The hypothesis is that format-associated computation can tolerate reduced precision while preserving other computation in BF16. This is a heuristic requiring measured accuracy checks. SVD association alone does not prove that a channel is safe to quantize or establish causal semantic specialization.

## Global, layer-adaptive INT4 channel budget

The configured fraction $f$ controls total intermediate-channel membership across all layers:

$$
\sum_\ell k_\ell=f\sum_\ell m_\ell.
$$

It is not a fixed percentage in every layer and is not a whole-model storage-saving ratio. The default fraction is 0.5.

An original-model guide pass estimates each layer's format-allocation priority. The allocator distributes the global count according to bounded priorities, preserving nonempty BF16 and INT4 branches. It prefers group-aligned counts when compatible with the exact target; otherwise it uses individual-channel allocation. All-zero priorities trigger a recorded uniform-priority fallback. Nonintegral target counts are rejected unless nearest-channel rounding is explicitly enabled.

During progressive conversion, candidate failures can reduce the current layer's INT4 count and redistribute the remainder to unconverted layers. The global count stays fixed. This adapts layer widths without silently relaxing the requested total INT4-channel count.

## Progressive calibration and candidate acceptance

1. Freeze the original BF16 model and collect format/reference token catalogues and guide features.
2. Estimate initial per-layer priorities and assign the global INT4-channel budget.
3. Visit MLPs in layer order. Refresh the current layer's guide activations under the already converted prefix.
4. Recompute SVD-guided channel proposals at the assigned or retried width.
5. Verify unquantized partition reconstruction, then compare quantization clips. The defaults include 1.0 and 0.99.
6. Evaluate actual local MLP reconstruction error and cumulative training-side search accuracy/KL; separately verify eligible candidates.
7. If no candidate meets the thresholds, select the best finite, storage-saving candidate by search accuracy, teacher KL and local error. Mark it `best_effort`, rather than claiming it passed.
8. Commit the selected split and update the remaining allocation while preserving the global count.
9. Run the official full split according to the selected evaluation mode. `--stripv11_final_eval_only` avoids full official evaluation after every intermediate conversion; it does not remove guide/search/verification checks.

Default quality thresholds include one percentage point of cumulative accuracy loss, teacher-choice KL at most 0.02, and local MLP relative squared error at most 0.05. These are configurable acceptance criteria, not guarantees. If no finite storage-saving candidate exists, the implementation raises an error rather than inventing a successful result.

## Packed representation and storage accounting

`PackedW4Linear` uses signed symmetric values in [-7,7], encoded as two nibbles per byte, with FP32 scales per output row/input group. The default group size is 64. Zero groups use a safe nonzero scale. Group padding is included in the actual packed storage.

For $k>0$, hidden width $d$, intermediate width $m$, group size $g$, and unchanged bias storage $B_b$, a split MLP's storage is

$$
B_M(k)=6d(m-k)
+2k\left\lceil\frac d g\right\rceil\left(\frac g2+4\right)
+d\left\lceil\frac k g\right\rceil\left(\frac g2+4\right)+B_b.
$$

The first term counts all three BF16 slices. The next terms include packed codes, FP32 scales and input-group padding for the INT4 Gate/Up and Down matrices. Gate/Up biases are partitioned by channel; the original Down bias appears once. Original channel indices are diagnostic metadata rather than an extra reconstruction factor.

Consequently, a channel fraction $f$ does not imply $0.75f$ whole-model savings. Scales, padding, unchanged attention, embeddings, norms and the LM head all matter. `tensor_bytes` measures registered physical tensor storage, deduplicating shared storage; temporary dequantization workspaces and allocator reservations are reported separately when profiled.

## Execution and latency limits

The original `SplitPrecisionMLP` reference forward dequantizes packed matrices for PyTorch linear operations. Its real packed storage does not imply fused low-bit execution or a latency improvement.

The separate [accel](../accel) integration provides optional packed W4A16 kernels and fused split-MLP variants. Reference V11 and accelerated V11-style runs must identify their execution backend and compare the same weights and inputs. Two branches, extra GEMMs, nonlinearities and branch addition can still introduce overhead; quantization alone is not a speedup theorem.

## Evaluation provenance and outputs

The original V11 reasoning runner uses its pure-prompt classification path. It must not be assumed to share the later V13/V14 GISP continuation-likelihood protocol. Record the task, complete input construction, official split, sample count, scoring protocol, source hashes and backend for each comparison. Incompatible historical accuracy figures should not be pooled into a single equivalent-method comparison.

Typical task-level results are under `outputs/stripv11/{model}/{dataset}/stripv11/{run}/`, with logs under the corresponding `logs/stripv11/` tree. Allocation JSON/CSV files record total/per-layer counts, priority and retries; partition files record both channel memberships and branch shapes; calibration/trial records expose acceptance and best-effort fallback. Newer repository artifact-organizing utilities may relocate large diagnostic arrays to `npz_artifacts`; final figures and readable tables should remain with experiment summaries. Checkpoint weights are not written by the ordinary V11 experiment path.

V11 preserves attention and every intermediate channel. V14's current `hybrid_qkvo_w4` method differs: it jointly budgets actual whole-model storage using QK/VO structural pruning and MLP precision conversion. Its MLP channel-count plots must distinguish INT4 conversion from actual channel deletion.

[Revision index](revision_index.md) · [Previous](ver11.3.md)

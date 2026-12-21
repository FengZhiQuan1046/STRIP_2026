# STRIPv15.1: Dataset-conditioned DEU-guided MLP INT2 allocation

## Status and objective

This document specifies a proposed method, not completed experimental results. The default backbone is `Qwen/Qwen3-4B`. The goal is to produce a distinct compressed checkpoint for each reasoning dataset and whole-model storage target. A checkpoint selected for one dataset is static at inference time; it does not change its quantization mask for individual questions.

The main-method implementation is available under `methods/stripv15_1/`, with entry point `run_stripv15_1.py`. The GPU1 campaign uses all eight calibration tasks, four whole-model byte targets, and one seed. It evaluates each completed model on its target task first and then the other seven tasks. Research ablations and multiple-seed significance checks remain separate experiments; no pending score is a result.

The motivation comes from Xue and Andrzejak, *SVD as a Fast Interpretability Method for Transformers* (ICML 2026): https://proceedings.mlr.press/v306/xue26a.html. Their Detector-Effector Units (DEUs) are rank-one terms of an MLP projection, and Subspace Contribution Analysis (SCA) scores their contribution to a target prediction. V15.1 adapts that diagnostic idea to **dataset-conditioned quantization sensitivity**. It does not claim that the paper proposed a quantization method, that a DEU is an individual weight, or that its GPT-2 results establish performance on Qwen3-4B.

## Model and deployable representation

Start each dataset-target run from a fresh frozen BF16 checkpoint. Keep Attention, normalization, embeddings, LM head, RoPE, and all tensor dimensions unchanged and BF16. Only the MLP Gate, Up, and Down weights may change precision. Each layer has a set $Q$ of INT2 intermediate channels and a complementary set $C$ of BF16 channels. The same channel membership applies to Gate rows, Up rows, and Down columns:

| Projection | INT2 slice | BF16 slice |
| --- | --- | --- |
| Gate | Rows in $Q$ | Rows in $C$ |
| Up | Rows in $Q$ | Rows in $C$ |
| Down | Columns in $Q$ | Columns in $C$ |

For an MLP input $x$, define $z_j(x)=\operatorname{SiLU}((Gx)_j)(Ux)_j$. The original MLP output is $M(x)=Dz(x)$. The deployed mixed-precision output sums the original BF16 contributions of $C$ and the packed INT2 contributions of $Q$. Every original channel remains present. No SVD factors, DEU masks, full BF16 copies of selected channels, or task-specific routing are required at inference time.

Use independent groups of 64 input weights, one FP32 scale per group, four signed reconstruction levels $\{-3,-1,+1,+3\}$, and four packed codes per byte. For a group, $s=\max|w|/3$; encode with thresholds $-2s$, $0$, and $2s$. Zero-scale groups reconstruct as zero. Build the selected Down-column matrix before its final quantization so packing and padding match the deployed branch. Retain BF16 activations and outputs.

## Why a DEU can guide channel selection

Qwen3 uses a gated MLP, $z(x)=\operatorname{SiLU}(Gx)\odot Ux$. The paper's simple two-projection MLP formula therefore does not directly describe the complete Qwen3 MLP. However, the final Down projection remains exactly linear in $z$. For layer $\ell$, decompose its original Down matrix as $D=U\Sigma V^\top$. A Down DEU has detector $v_i$, effector $u_i$, and gain $\sigma_i$. Its output contribution is $\sigma_i u_i(v_i^\top z)$.

For a dataset example, let $g$ be a task-specific direction at the **Down output**. Adapted SCA gives

$$
c_i(x,g)=\sigma_i(v_i^\top z(x))(u_i^\top g).
$$

The dataset changes the distribution of $z$ and $g$, so the same original weight matrix can have different relevant DEUs on different tasks. A DEU is a direction spanning many intermediate channels; it cannot be translated into an INT2 channel simply by taking its singular-vector index. V15.1 instead uses DEU relevance to weight the **measured error from quantizing each deployable channel**.

## Dataset-specific calibration and task direction

Use the eight reasoning tasks ARC Challenge, ARC Easy, BoolQ, HellaSwag, OpenBookQA, PIQA, SIQA, and Winogrande. For each task $D$, form a separate calibration guide from complete questions and every answer option in that task's training split. Use seed 0, a default 64,000-token budget per task, and the exact zero-shot prompt and answer-continuation encoding used for evaluation. Split complete training questions into disjoint `fit` and `selection` subsets before computing scores. No official evaluation question, answer, or metric may influence the mask, thresholds, or candidate choice. Record source indices, request hashes, split hashes, actual tokens, and task configuration hashes.

For each fit question, compute the original BF16 teacher's answer-option loglikelihoods $\ell(c\mid x)$. Define the gold-versus-alternatives margin

$$
m_D(x)=\ell(c^*\mid x)-\log\sum_{c\ne c^*}\exp\ell(c\mid x).
$$

Backpropagate this scalar through the frozen teacher to obtain $g_{\ell,t}=\partial m_D/\partial y_{\ell,t}$ at each sampled layer-$\ell$ MLP Down output position $t$. No parameter update is performed. Weight sampled positions consistently with the answer-continuation likelihood, and log the exact position rule. This gradient is a **local task contrast direction**, not the paper's target-token embedding. It accounts for the model's unchanged suffix and the complete answer options. Gradients and DEU statistics come only from the `fit` subset.

The execution uses three of each four complete training questions for fitting. Remaining questions form the selection pool; use its first complete groups up to 64 option sequences as the fixed KL probes. Select one deterministic uniformly indexed answer-prediction position per fit option and give sampled options equal weight. Compute the margin over all answer tokens and options before sampling its gradient; sampling only limits the stored positions. Save the complete source memberships and the used selection subset. These finite-sample choices are fixed before official evaluation.

## DEU-guided channel ranking

Compute a deterministic rank-$k$ approximation of the original Down matrix once per layer, shared across task runs: default $k=128$, randomized SVD with oversampling 16, two power iterations, seed 0, and FP32 arithmetic. Record the decomposition residual $\|D-U_k\Sigma_kV_k^\top\|_F/\|D\|_F$. A truncated SVD is only a guide; it is not used to reconstruct the deployed weights.

On dataset $D$'s fit examples, estimate each retained DEU's relevance using **original-teacher** activations and gradients as

$$
a_{\ell i}(D)=\mathbb E_{x,t\in D_{\rm fit}}\left|\sigma_i(v_i^\top z_{\ell,t})(u_i^\top g_{\ell,t})\right|,
\qquad
\bar a_{\ell i}=\frac{a_{\ell i}}{\sum_{r=1}^k a_{\ell r}+\epsilon}.
$$

Absolute contribution retains both helpful and opposing directions; a small average signed value alone is not evidence of irrelevance. Save the relevance vector and its sample count separately for each dataset. If all relevance values are numerically zero, set the DEU term below to zero and report this fallback.

When processing a layer after earlier layers have been compressed, capture that layer's inputs from the committed student prefix. For each intermediate channel $j$, estimate its standalone INT2 perturbation on those same dataset-fit inputs:

$$
\delta y_j(x)=D_{:,j}z_j(x)-\widetilde D_{:,j}\widetilde z_j(x),
\qquad
\widetilde z_j=\operatorname{SiLU}((\widetilde Gx)_j)(\widetilde Ux)_j.
$$

The tildes in this **ranking proxy** use the specified INT2 format. Quantizing a standalone or full-width Down matrix may form different groups from the final selected-column matrix, so proxy scores must never be reported as deployed candidate error. Define

$$
s_{\ell j}(D)=
\mathbb E\|\delta y_j\|_2^2
+\lambda\,d_\ell\,\mathbb E\sum_{i=1}^k\bar a_{\ell i}(D)(u_i^\top\delta y_j)^2
+\mu\,\mathbb E\frac{(g_{\ell,t}^\top\delta y_j)^2}{\|g_{\ell,t}\|_2^2+\epsilon}.
$$

Here $d_\ell$ is the Down output width; it keeps the normalized DEU term on a comparable scale. Start with $\lambda=1$ and $\mu=1$, fixed before viewing official scores. The first term retains all directions, including SVD residual directions. The second weights quantization error in DEUs relevant to this dataset. The third directly penalizes perturbations along the gold-versus-alternatives direction. Rank channels by **smallest** $s_{\ell j}(D)$ first, with channel index as a deterministic tie-breaker. The score proposes candidate memberships only; it does not replace real packed evaluation.

## Exact storage allocation and candidate selection

For requested whole-model saving $r\in\{0.20,0.30,0.40,0.50\}$, let $B_0$ be fresh BF16 registered-tensor bytes and $B_{\rm target}=\lfloor(1-r)B_0\rfloor$. Compute the exact saving table $S_\ell(k)$ for every legal INT2 channel count in every layer, including BF16 slices, packed codes, FP32 scales, Down padding, and persisted membership metadata. Do not assume each additional channel saves equal bytes. Reject an infeasible target if the sum of layer capacities cannot reach it. Attention saves zero bytes.

Persist channel indices as INT32 buffers and include them in the saving tables. Reserve up to 1 MiB within the global 0.005 saving tolerance for serialized checkpoint headers. After saving the full packed checkpoint, verify its actual file size also meets the requested saving within that tolerance. Preserve tied tensor storage when copying checkpoints to CPU.

Checkpoint format 2 reconstructs channel membership directly from the registered `selected_indices` buffers. It omits the duplicate Python membership lists that inflated the earlier checkpoint headers; all weight tensors and selection decisions remain identical. The loader also accepts the original format. The runner supports `--resume`, preserves completed evaluations and original source snapshots, and records recovery source fingerprints separately.

Process layers in order. Allocate the remaining byte need across the current and future layers, reserving exact future capacity. Dataset-specific fit scores may influence this allocation, but bytes remain a hard constraint and must never be used as a quality reward or denominator. For each feasible count near the allocated need, take the first $k$ channels in that dataset's ranking, construct the actual packed mixed-precision MLP, and measure local block-output error. Shortlist up to three candidates. A zero-INT2 candidate is considered only when its local allocation is zero.

On the **held-out training-side selection subset of the same dataset**, compare the shortlisted candidates by original-teacher choice-posterior KL. For each complete question, normalize answer-option continuation loglikelihoods into a choice distribution $p_T(c\mid x)$ for the original full BF16 teacher and $p_a(c\mid x)$ for candidate $a$. Compute

$$
L_D(a)=\frac{1}{|D_{\rm selection}|}\sum_{x\in D_{\rm selection}}
\sum_{c\in C(x)}p_T(c\mid x)\log\frac{p_T(c\mid x)}{p_a(c\mid x)}.
$$

Measure $L_D(0)$ using the same already-compressed prefix, with the current MLP left BF16. Select among byte-feasible finalists by the incremental KL $L_D(a)-L_D(0)$; use correct-answer margin drop and local block-output error only as tie-breakers. Cache each original-teacher distribution once. Commit the winning MLP before capturing the next layer. Record every considered count, membership, actual bytes, local error, KL, baseline KL, and tie-break outcome. Check actual post-packing relative MLP-output error; use 0.05 as the initial diagnostic threshold and report violations separately from storage feasibility.

## Evaluation, controls, and interpretation

For every dataset $D$ and target $r$, produce one checkpoint and evaluate it on $D$'s untouched official evaluation split with native `acc`/`acc_norm` and zero-shot answer-continuation likelihood. Also evaluate that checkpoint on the other seven official splits to measure transfer. The cross-task score matrix is descriptive; it must not be used to revise the checkpoint. Compare against the shared V15 mask at the **same actual model bytes**, prompt protocol, seed, and evaluation requests. Include two ablations at matched bytes: dataset-specific channel error without DEU terms ($\lambda=\mu=0$), and dataset-specific DEU score with $\mu=0$. These distinguish gains from dataset conditioning, DEU weighting, and the direct margin term. Use multiple calibration seeds for any final statistical claim.

Report per-task quality, cross-task quality, actual whole-model bytes, membership overlap between tasks, DEU relevance concentrations, local error, teacher KL, warm inference latency, and peak memory. A positive result requires improved held-out target-task quality at matched storage without selecting a mask from official evaluation scores. DEU relevance is a ranking hypothesis, not proof that quantizing a low-relevance channel is harmless; nonlinear Gate/Up effects and simultaneous Down packing require the candidate checks above.

## Project placement and execution

Keep the specification in `version_record/ver15.1.md`. Put new algorithm code under `methods/stripv15_1/`, a public entry point at `run_stripv15_1.py`, and GPU launchers under `cmd/stripv15_1_reasoning/`. Put reusable low-bit kernels in `core/`, checks in `tests/`, readable summaries in `logs/`, predictions in `outputs/`, and large SVD arrays or memberships in `npz_artifacts/`. Use a new algorithm identifier such as `mlp_channel_int2_deu_dataset_kl_v1`, a separate run ID and source fingerprint for every dataset-target pair, and tmux for GPU experiments. Existing V15 results must remain identified as V15.

Before reporting Qwen3-4B results, verify on a small Qwen3 model that Attention and all non-MLP tensors remain bitwise identical and BF16, all MLP channels remain represented, packed INT2 output matches the reference path, byte targets are exact across Down group boundaries, fit and selection questions are disjoint, and changing the calibration dataset can change the ranking while fixed seeds reproduce it.

## Controlled 1-bit variant

The 1-bit variant uses the same dataset-conditioned DEU score, margin-gradient term, complete-question split, candidate teacher KL, layer allocation, and official evaluation protocol. Its identifier is `mlp_channel_int1_deu_dataset_kl_v1`. Requested savings remain whole-model registered-storage reductions of 0.20, 0.30, 0.40, and 0.50. Each dataset-target pair starts from original BF16 weights and recomputes its channel ranking using binary quantization perturbations.

For each group of 64 input weights, pad its final input group with zeros, use its mean absolute value as an FP32 scale, and encode each weight's sign with one bit. Zero maps to the positive sign; reconstruction levels are negative scale and positive scale. A zero-scale group reconstructs to zero. Pack eight codes per byte. Count 8 code bytes plus 4 scale bytes per stored group, including padding. Build selected Down columns before final packing. Activations and all non-MLP weights remain BF16.

The implementation accepts `--bits 1`; the dedicated launcher is `cmd/stripv15_1_reasoning/run_1bit.sh`. Separate results, checkpoints, and numeric artifacts use the `stripv15_1_1bit` family. Checkpoints explicitly record `bits=1`; older checkpoints without this field remain 2-bit. Existing internal `int2_*` module keys are retained only for checkpoint naming compatibility; the packed module's bit count and checkpoint metadata determine the actual representation.

The optional `--teacher-run` reuses only bit-independent original-BF16 SVD factors, margin gradients, DEU relevance, and selection-option likelihoods. It verifies backbone and calibration settings, teacher-extraction source definitions, the full data manifest, complete option ordering, token/label tensors, and fit membership. Record the source run and teacher-cache hash. Binary perturbation scores, channel memberships, packed candidates, student checkpoints, and official scores are newly computed; no INT2 student mask or result is reused.

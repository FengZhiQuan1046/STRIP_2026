# STRIPv12 — Mixed-Precision Quantization of SVD Components

**Status — Three ablations implemented and tested on a tiny CPU model. Full-scale validation is pending.** The allocation ratios and matrix sizes below illustrate the calculations. The study asks whether using quantization sensitivity and semantic information to assign precision improves reasoning accuracy under the same MLP storage budget as dense INT4.

## 1. Scope and constraints

- Compute a reduced SVD separately for the Gate, Up, and Down projections in every MLP layer of Qwen3-4B, 8B, and 14B. Retain all $r=\min(m,n)$ components and assign each to exactly one precision group (BF16, INT8, INT4, or INT2).
- Freeze the entire model. Run inference without training or LoRA. Leave attention, embeddings, normalization, the LM head, and any original biases unchanged. Keep activations in BF16.
- [STRIPv11](stripv11.md) assigns the Gate and Up rows and the Down column of each intermediate neuron together. V12 assigns individual singular components independently within each projection. Component indices have no shared meaning across projections.
- Use one MLP storage budget in bytes across the model. Precision ratios may vary by layer and projection. A precision group may be empty.

## 2. Weight representation and forward pass

For a PyTorch weight matrix $W\in\mathbb R^{m\times n}$, compute the decomposition in FP32. The equations use column vectors for inputs.

$$
W=U\Sigma V^T=\sum_{i=1}^{r}\sigma_i u_i v_i^T.
$$

Let $I_b$ contain the indices assigned to $b$ bits. These disjoint sets cover every component. Assign the same bit width to $u_i$ and $v_i$, and store $\sigma_i$ in BF16. Let $\widehat U_b,\widehat V_b$ denote the dequantized factors for each group.

$$
\widehat W x=\sum_{b\in\{2,4,8,16\}}
\widehat U_b\big[\sigma_b\odot(\widehat V_b^T x)\big].
$$

Sum the outputs of all precision groups within each projection. Add any bias once, then apply the original SwiGLU operations in order.

$$
h=\operatorname{SiLU}(\widehat W_gx)\odot(\widehat W_ux),
\qquad y=\widehat W_dh.
$$

Sum the Gate outputs before applying SiLU. Applying SiLU separately within each group changes the nonlinear response. Multiplying each group only by its matching Up group also omits cross-group terms. In exact arithmetic, the full unquantized decomposition reconstructs the original matrix. Even with all factors in BF16, rounding and operation order can introduce error.

### Example — Qwen3-4B Up projection

The shape of $W$ is $[9728,2560]$. The following distribution is illustrative. The allocator does not prescribe fixed ratios.

| Precision | Components | Share | $U_b$ shape | $V_b^T$ shape |
|---|---:|---:|---|---|
| BF16 | 128 | 5% | [9728, 128] | [128, 2560] |
| INT8 | 384 | 15% | [9728, 384] | [384, 2560] |
| INT4 | 1024 | 40% | [9728, 1024] | [1024, 2560] |
| INT2 | 1024 | 40% | [9728, 1024] | [1024, 2560] |

The weighted average is $0.05(16)+0.15(8)+0.4(4)+0.4(2)=4.4$ bits.

## 3. Quantization formats and storage costs

Store $U^T$ and $V^T$ row by row so that each row belongs to a single component. Divide each row independently into groups of 64 coefficients, zero-pad the last group, and store one FP32 scale per quantized group. Changing one component's precision then leaves neighboring scales unchanged.

- Store BF16 coefficients directly without scales.
- For INT8 and INT4, use the symmetric absmax scheme from the [MLP baselines](mlp_baselines.py). Set $q=2^{b-1}-1$ and $s=\max|w|/q$. Store $\operatorname{clip}(\operatorname{round}(w/s),-q,q)$. Set $s=1$ for all-zero groups.
- For INT2, the proposed reconstruction levels are $s\{-3,-1,1,3\}$ with $s=\max|w|/3$. Choose the nearest level and break ties with the smaller code. Set $s=0$ for all-zero groups. Other groups cannot represent zero exactly, so include this error in the sensitivity estimate.
- Pack two INT4 or four INT2 coefficients per byte. Verify correctness with dequantization followed by matrix multiplication. Measure peak memory and latency separately.

Let $g(d)=\lceil d/64\rceil$. The base storage cost of one component in bytes is

$$
C_i(b)=
\begin{cases}
2(m+n)+2 & b=16,\\
[g(m)+g(n)](64b/8+4)+2 & b\in\{2,4,8\}.
\end{cases}
$$

The final 2 bytes store the BF16 singular value. Count any deployed indices, offsets, alignment padding, and other metadata separately. Reordering both factors and singular values by precision lets inference omit original component IDs. Keep diagnostic files separate.

**Compare actual storage in bytes.** Counting coefficients alone, the 4B example requires 47.50 MiB for dense BF16, 23.75 MiB for INT8, and 11.875 MiB for INT4. The 4.4-bit SVD representation requires 16.50 MiB because the full decomposition stores more coefficients.

| Model | Hidden / Intermediate | Coefficient multiplier $r(m+n)/(mn)$ | Mean bits matching dense INT4 (coefficients only) |
|---|---|---:|---:|
| Qwen3-4B | 2560 / 9728 | 1.263 | 3.17 |
| Qwen3-8B | 4096 / 12288 | 1.333 | 3.00 |
| Qwen3-14B | 5120 / 17408 | 1.294 | 3.09 |

For the main experiment, set $B$ to the actual storage of the same model's baseline4bit Gate, Up, and Down projections, including scales. The whole-model model_tensor_bytes field includes unrelated weights. After packing, verify the budget by counting each underlying tensor storage allocation once.

## 4. Calibration and importance

Sample a fixed set of calibration prompts from the training split only. Record the seed, example IDs, and sampled positions. Reuse V11 prompts and answer scoring, excluding padding. Collect the inputs $x$ to Gate and Up and the SwiGLU intermediate values $h$ entering Down. Below, $x$ denotes the actual input to each projection.

### 4.1 Singular values and activations

$$
S_i=\frac{\sigma_i^2}{\sum_j\sigma_j^2+\epsilon},
\qquad A_i=\sigma_i^2\mathbb E[(v_i^Tx)^2].
$$

$S_i$ measures weight energy and $A_i$ measures output energy during calibration. Each can serve as an independent ablation criterion.

### 4.2 Semantic and formatting associations

Use prompt positions to identify newlines, colons, option labels, and an explicit list of stopwords. Preserve negations and distinguish option labels from letters in the text. Treat the remaining visible content as a proxy for semantic tokens. Compute mean energy within each category.

$$
E_{i,c}=\sigma_i^2\mathbb E_{x\in c}[(v_i^Tx)^2],
\qquad R_i=\frac{E_{i,sem}}{E_{i,sem}+E_{i,fmt}+\epsilon}.
$$

If either category lacks samples or both energies are zero, set $R_i=0.5$ and record the fallback. Ablations will test whether this association with token positions predicts task performance after quantization.

### 4.3 Quantization sensitivity

Estimate the output error of each component at all four candidate precisions, including BF16 rounding error.

$$
D_i(b)=\mathbb E_x\left\|
\sigma_i u_i(v_i^Tx)-\widehat\sigma_i\widehat u_i(\widehat v_i^Tx)
\right\|_2^2.
$$

Set $a=\sigma_i v_i^Tx$ and $c=\widehat\sigma_i\widehat v_i^Tx$. Accumulate the following expression using block matrix multiplication to avoid materializing each rank-one matrix.

$$
D_i(b)=\|u_i\|^2\mathbb E[a^2]+\|\widehat u_i\|^2\mathbb E[c^2]
-2(u_i^T\widehat u_i)\mathbb E[ac].
$$

Accumulate in high precision and check numerical error. Summing individual component errors ignores cross terms and error propagation through SiLU and subsequent layers. Evaluate the assembled model to measure the combined effect.

## 5. Global precision allocation

Let $i$ index a layer, projection, and component jointly. Minimize the following objective under the global storage constraint.

$$
\min_{b_i\in\{2,4,8,16\}}\sum_i L_i(b_i),
\quad L_i(b)=(1+\lambda R_i)D_i(b),
\quad \sum_i C_i(b_i)+C_{meta}\le B.
$$

The parameter $\lambda\ge0$ controls the preference for semantic content. Start by comparing $\lambda=0$ and $1$. Use only a held-out subset of the training data for tuning. Since $D_i$ already incorporates singular values and activations, the main objective avoids multiplying by $S_i$ or $A_i$ again.

### Greedy allocation

1. Start every component at INT2. If this minimum cost exceeds $B$, record the minimum requirement and shortfall and mark the configuration infeasible.
2. Consider every higher precision that reduces error, including upgrades that skip intermediate levels. For a transition $b\to b'$, compute

$$
G_i(b,b')=\frac{L_i(b)-L_i(b')}{C_i(b')-C_i(b)}.
$$

3. Use a max-heap to select the affordable upgrade with the greatest error reduction per byte. Break ties deterministically by layer, projection, component ID, and target bit width.
4. Update the remaining budget and the candidates for that component. Discard stale entries. If the top upgrade exceeds the remaining budget, continue checking other candidates.
5. Stop when no affordable upgrade has positive gain. Record unused bytes, per-layer allocations, and estimated error. Verify the actual storage limit after packing.

Greedy allocation gives an approximate solution. On small matrices, compare it with an exact multiple-choice knapsack solution to measure the optimality gap. If quality falls below expectations, retain the feasible result and report the degradation.

## 6. Experiments and validation

| Experiment | Allocation criterion |
|---|---|
| baselinebf16 / baseline8bit / baseline4bit | Existing dense MLP controls |
| stripv12_sv | $L_i(b)=S_i 2^{-2b}$ |
| stripv12_activation | $L_i(b)=A_i 2^{-2b}$ |
| stripv12_semantic | $L_i(b)=(1+\lambda R_i)A_i 2^{-2b}$ |
| stripv12_sensitivity | $L_i(b)=D_i(b)$ |
| stripv12 | $L_i(b)=(1+\lambda R_i)D_i(b)$ |

The first three ablations use $2^{-2b}$ as a simplified error proxy. Check its reliability at low precision. All V12 variants share the same MLP byte limit, calibration examples, quantization formats, and evaluation settings.

- **Datasets.** Use ARCC, ARCE, BoolQ, HellaSwag, OBQA, PIQA, SIQA, and WinoGrande. Calibrate independently for each task in the first version and label the results as task-specific.
- **Correctness.** Check FP32 reconstruction, disjoint and exhaustive component assignment, packing and unpacking consistency, all-zero groups, tail padding, unchanged attention weights, and zero training steps.
- **Quality.** After fixing the allocation, evaluate once on the full official evaluation split. Report accuracy, the percentage-point difference from BF16, KL divergence between answer distributions, and mean accuracy across all eight tasks. Exclude official evaluation data from bit allocation.
- **Resources.** Report MLP bytes, total model bytes, effective bits per original MLP weight, component counts by precision, peak GPU memory, and inference latency under identical hardware and batch settings.

### Recommended file layout

```text
logs/stripv12/{mode}/{model}/{dataset}/
    logging_{mode}.log

outputs/stripv12/{mode}/{model}/{dataset}/
    run_config.json
    allocation.csv
    component_scores.csv
    metrics.json
    predictions.jsonl
```

Format dictionaries in logs and JSON reports across multiple lines with two-space indentation. Keep one prediction per line in JSONL. Record the layer, projection, component ID, bit width, actual bytes, and estimated error in the allocation table so the decisions can be reconstructed.


## 7. Running the three implemented modes

The reasoning runner accepts `stripv12_activation`, `stripv12_semantic`, and `stripv12_sensitivity`. The combined method and singular-value ablation remain proposals. Example from the repository root:

```bash
python run_reasoning.py --mode stripv12_activation \
  --task_name arcc --model_name_or_path Qwen/Qwen3-4B \
  --cache_dir /workspace/P78123011/cache --seed 25252 \
  --stripv12_samples 16 --per_device_eval_batch_size 1
```

Change only the mode for a matched comparison. The semantic mode accepts `--stripv12_lambda` (default 1.0). Each run samples up to 16 training examples by default, uses the baseline task length limits and reads the existing prompt files under `cache/stripv6_reasoning_matched_raw/`. Explicit file and length arguments override these defaults. Use separate output directories for repeated runs that you want to keep.

The implementation stores temporary FP32 SVD factors under the output directory during allocation. Allow approximately 52 GiB of temporary disk space for Qwen3-14B, plus space for reports. The runner reports accuracy, margin, component counts and storage. Cross-run BF16 comparisons, KL and hardware benchmarking remain separate analyses.

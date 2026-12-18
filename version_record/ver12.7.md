# v12.7: Global equal thirds without INT2

## Identity and status

Current V12; original label: v12-v5_global_thirds. Full specification copied below. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Disable INT2 and assign equal global counts to BF16, INT8 and INT4. Nested selection first makes two thirds INT8-eligible and then makes one third INT4. Evaluate whole-model 16→8→4 stages. Activation, semantic and sensitivity remain distinct methods. Allocation is fixed from original-teacher calibration, not refreshed after every stage. This retrospective v12.7 is the same historical policy named v12-v5, not a new algorithm.

## Evidence

- [logs/summaries/stripv12/Qwen3-4B/v12-v5_global_thirds_20261215_173425](../logs/summaries/stripv12/Qwen3-4B/v12-v5_global_thirds_20261215_173425)
- [stripv12_runtime.py](../methods/stripv12/stripv12_runtime.py)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

The three methods `stripv12_activation`, `stripv12_semantic` and `stripv12_sensitivity` belong to this policy family. Their scoring differs; they are not identical experiments. Historical v12-v4 maps to v12.6 here, and historical v12-v5 maps to v12.7.

## Complete current specification

# STRIPv12 — Progressive Mixed-Precision SVD Components

## 1. Current implementation

The active revision is **v12-v5**, recorded as `v12-v5_global_thirds` in metrics. It assigns SVD components across all MLP layers to three final precision groups, **BF16, INT8 and INT4**, with exactly one third of the total component count in each group. INT2 is disabled in the active allocation and execution stages.

Allocation is global across layers and across Gate, Up and Down projections. Individual layers and projections have adaptive precision shares and may have empty groups. The quota counts components. Weight bytes are measured separately, and no storage cap is enforced.

The three implemented modes are:

| Mode | Component loss |
|---|---|
| `stripv12_activation` | $L_i(b)=A_i2^{-2b}$ |
| `stripv12_semantic` | $L_i(b)=(1+\lambda R_i)A_i2^{-2b}$ |
| `stripv12_sensitivity` | $L_i(b)=D_i(b)$ |

The implementation freezes the pretrained model, uses no optimizer or LoRA, and changes only the MLP projections. Attention, embeddings, normalization and the LM head retain their original weights. Activations remain BF16.

Source files are [stripv12_runtime.py](../methods/stripv12/stripv12_runtime.py), [stripv6_layer_prompt.py](../methods/stripv6/stripv6_layer_prompt.py), [stripv12_step_report.py](../methods/stripv12/stripv12_step_report.py), [stripv12_plots.py](../methods/stripv12/stripv12_plots.py) and [stripv12_paths.py](../methods/stripv12/stripv12_paths.py).

## 2. SVD representation

For each projection weight $W\in\mathbb R^{m\times n}$, compute a reduced FP32 SVD and retain all $r=\min(m,n)$ components:

$$
W=U\Sigma V^T=\sum_{i=1}^{r}\sigma_i u_i v_i^T.
$$

Gate, Up and Down have independent decompositions. Their component indices have no shared meaning. In contrast, [STRIPv11](../docs/guides/stripv11.md) partitions matching intermediate neurons into two complete MLP branches.

For each component, assign both $u_i$ and $v_i$ the same bit width. Store $\sigma_i$ in BF16. Each projection evaluates

$$
\widehat W x=
\sum_{b\in\{4,8,16\}}
\widehat U_b\left[
\widehat\sigma_b\odot(\widehat V_b^Tx)
\right].
$$

An original bias is added once after summing all precision groups. Preserve the original SwiGLU order:

$$
h=\operatorname{SiLU}(\widehat W_gx)\odot(\widehat W_ux),
\qquad y=\widehat W_dh.
$$

All Gate groups are summed before SiLU, and all Up groups are summed before multiplication. Full-rank FP32 SVD reconstructs the source matrix within numerical tolerance. BF16 factors, BF16 singular values and the additional intermediate rounding can still change outputs.

### Shapes and global quotas

For a Qwen3-4B Up weight with shape $[9728,2560]$, $U$ has shape $[9728,2560]$ and $V^T$ has shape $[2560,2560]$. A group with $k_b$ selected components stores $U_b^T$ as $[k_b,9728]$ and $V_b^T$ as $[k_b,2560]$.

The allocator determines $k_b$ separately for each projection. Only the sums across the entire model are fixed.

| Model | Layers | Hidden / intermediate size | Total Gate/Up/Down SVD components | Final components per precision |
|---|---:|---|---:|---:|
| Qwen3-4B | 36 | 2560 / 9728 | 276480 | 92160 |
| Qwen3-8B | 36 | 4096 / 12288 | 442368 | 147456 |
| Qwen3-14B | 40 | 5120 / 17408 | 614400 | 204800 |

The current allocator requires the total component count to be divisible by three and raises an error otherwise.

## 3. Calibration and the three scoring methods

Use a seeded permutation of the training split and select up to `--stripv12_samples` examples, default 16. The run config records their indices and the answer symbols. Calibration uses all visible, unpadded token positions from those examples after tokenization and truncation.

All scores are collected from the original, unchanged teacher. Gate and Up share the captured MLP input. Down uses the original teacher's SwiGLU intermediate activation. The model remains unchanged until every component has been scored and the global allocation is fixed.

This revision is progressive in its whole-model precision stages. It does not refresh calibration after each downgrade or compensate earlier quantization errors.

### Activation mode

For the actual input $x$ to a projection, define

$$
A_i=\sigma_i^2\mathbb E[(v_i^Tx)^2],
\qquad L_i(b)=A_i2^{-2b}.
$$

This proxy favors retaining higher precision for directions with greater output energy. The factor $2^{-2b}$ approximates the precision dependence of error and does not directly measure each candidate's quantization error.

### Semantic mode

The implementation marks a position as formatting-associated if its decoded token contains a newline or colon, matches an explicit stopword, or matches the option-label heuristic. That heuristic checks a label in A–E or 1–5 followed by a colon at the start of a line. All remaining visible positions form the semantic proxy category.

This is a decoded-token heuristic. Tokenization can affect category membership, and the categories do not establish exclusive semantic ownership.

Compute class-conditional mean component energy:

$$
E_{i,c}=\mathbb E_{x\in c}\left[\sigma_i^2(v_i^Tx)^2\right],
\qquad
R_i=\frac{E_{i,sem}}{E_{i,sem}+E_{i,fmt}}.
$$

When either category has no positions, use $R_i=0.5$. Also use 0.5 for a component whose total class energy is zero. Then

$$
L_i(b)=(1+\lambda R_i)A_i2^{-2b},
$$

with `--stripv12_lambda` defaulting to 1.0.

### Sensitivity mode

Quantize the two factor vectors at each candidate precision and estimate the resulting component output error:

$$
D_i(b)=\mathbb E_x
\left\|\sigma_i u_i(v_i^Tx)-
\widehat\sigma_i\widehat u_i(\widehat v_i^Tx)\right\|_2^2.
$$

Let $a=\sigma_i v_i^Tx$ and $c=\widehat\sigma_i\widehat v_i^Tx$. The implementation evaluates

$$
D_i(b)=
\|u_i\|^2\mathbb E[a^2]
+\|\widehat u_i\|^2\mathbb E[c^2]
-2(u_i^T\widehat u_i)\mathbb E[ac].
$$

Quadratic terms accumulate in FP64, and small negative numerical results are clamped to zero. This includes factor and singular-value rounding. It omits cross-component error terms and downstream nonlinear error propagation.

Legacy helpers still compute an INT2 loss column. V12-v5 uses only the 16, 8 and 4 columns when selecting and executing components.

## 4. Global nested allocation

Let $N$ be the total number of components across every layer and projection. Begin with all components in BF16.

1. For every component, compute the incremental downgrade loss
   $\Delta_i(16\to8)=L_i(8)-L_i(16)$.
2. Select the lowest-loss $2N/3$ components globally as the INT8-eligible set $S_8$.
3. Within $S_8$, rank
   $\Delta_i(8\to4)=L_i(4)-L_i(8)$.
4. Select the lowest-loss $N/3$ components as $S_4\subset S_8$.

The final assignment is

$$
b_i^{final}=
\begin{cases}
4 & i\in S_4,\\
8 & i\in S_8\setminus S_4,\\
16 & i\notin S_8.
\end{cases}
$$

Ties use the flattened component index, ordered by layer, then Gate/Up/Down, then component index. There is no local quota and no division by bytes saved. Components in different projections compete using their raw measured or proxy losses.

The method is a sequential greedy selection under nested count quotas. It does not claim a globally optimal assignment for the complete nonlinear model. The implementation asserts that final global counts are equal thirds and that no component is assigned INT2.

## 5. Whole-model progressive evaluation

Fix the final allocation once, then evaluate these states:

| State | Representation | Global BF16 share | Global INT8 share | Global INT4 share |
|---|---|---:|---:|---:|
| Original reference | Original dense weights | 100% reference | 0% | 0% |
| SVD16 | Full SVD with BF16 factors | 100% | 0% | 0% |
| Stage 8 | Mixed SVD factors | 1/3 | 2/3 | 0% |
| Stage 4, final | Mixed SVD factors | 1/3 | 1/3 | 1/3 |

For stage $s\in\{16,8,4\}$, use

$$
b_i(s)=\max(b_i^{final},s).
$$

Rebuild every projection from the same original FP32 SVD factors at each stage. This prevents accumulated requantization of already rounded factors. Source factors remain in host RAM; no model or factor checkpoints are saved. Qwen3-14B requires approximately 52 GiB for these FP32 factors alone.

After the entire model reaches a stage, evaluate the complete official labeled split. Stage test scores are reported without modifying the allocation. Report accuracy, sample count, MLP bytes, percentage-point change from the previous state and change from the original dense BF16 reference.

SVD16 is a separate measurement because the factorized execution can differ from dense BF16 before any INT8 conversion. Incomplete stages have no inferred final score.

### Evaluation data and answer scoring

Use ARCC, ARCE, BoolQ, HellaSwag, OBQA, PIQA, SIQA and WinoGrande. Runs are task-specific. Read the existing prompt/response files in `cache/stripv6_reasoning_matched_raw/`. BoolQ includes the passage text preceding its question.

Feed the prompt directly to the frozen causal LM, without a chat template or generated chain of thought. Score answer-label aliases at the last visible input position, combining single-token spaced/unspaced aliases with logsumexp and masking unavailable choices.

Default maximum lengths match the baselines: ARCC/ARCE 200, BoolQ 900, HellaSwag 360, OBQA 128, PIQA/WinoGrande 240 and SIQA 128. Explicit file and length arguments override these defaults.

## 6. Quantization and resource accounting

Store $U^T$ and $V^T$ by component. For INT8 and INT4, split each row into groups of 64 coefficients, pad the last group, and store one FP32 absmax scale per group:

$$
q_b=2^{b-1}-1,
\qquad s=\max|w|/q_b,
\qquad z=\operatorname{clip}(\operatorname{round}(w/s),-q_b,q_b).
$$

For all-zero groups, use scale 1. Store the nonnegative code $z+q_b$. INT4 packs two codes per byte; INT8 uses one byte per code. BF16 factors and singular values are stored directly without quantization scales.

For $g(d)=\lceil d/64\rceil$, the base per-component storage cost is

$$
C_i(b)=
\begin{cases}
2(m+n)+2 & b=16,\\
[g(m)+g(n)](64b/8+4)+2 & b\in\{4,8\}.
\end{cases}
$$

The last two bytes store the BF16 singular value. Report actual registered tensor storage, including scales and any retained bias. `mlp_bytes` counts the factorized projections; `model_tensor_bytes` includes unchanged model weights as well. `dense_int4_reference_bytes` is a comparison reference, with `storage_cap_enabled=false`.

Equal component counts do not imply equal bytes. The full SVD has $r(m+n)$ factor coefficients compared with $mn$ dense coefficients. Host calibration factors, temporary dequantization workspaces and activations are separate from persistent model tensor bytes.

The current V12 forward dequantizes factors before its linear operations. The independent `accel/` prototype targets V11 packed linear and split-MLP modules and is not enabled by V12. Latency and peak memory require explicit measurement with matching hardware, batch size and input lengths.

## 7. Output layout

Run identifiers distinguish revisions and executions. All files use the canonical layout:

```text
outputs/stripv12/{model}/{dataset}/{mode}/{run}/
    run_config.json
    allocation.csv
    component_scores.csv
    stage_scores.csv
    stage_scores.json
    stage_scores.md
    operation_scores.csv
    stage_precision_counts.csv
    predictions_stage_16.jsonl
    predictions_stage_8.jsonl
    predictions_stage_4.jsonl
    predictions.jsonl
    metrics.json

logs/stripv12/{model}/{dataset}/{mode}/{run}/
    logging_{mode}.log
    stage_scores.md
    precision_stage_scores.png
    cumulative_pruning_accuracy.png

logs/summaries/stripv12/{model}/{run}/
    accuracy_comparison.png
    {mode}_{dataset}_precision_by_layer.png

logs/launches/stripv12/{model}/{mode}/{run}/
    driver.log
    queue.log
    {dataset}.log
```

Some launch-level queue logs also reside directly under `logs/launches/stripv12/`.

`allocation.csv` records final layer/projection/component precision, bytes and loss. `component_scores.csv` retains the legacy loss2 column for compatibility. `stage_precision_counts.csv` shows adaptive layer/projection counts at every stage. `operation_scores.csv` is a compatibility copy of the whole-model stage table.

`predictions.jsonl` duplicates final stage-4 predictions for existing consumers. JSON reports use two-space indentation; JSONL stores one prediction per line.

The stage figure uses a blue circle-and-line accuracy curve, a separate dense-BF16 reference and a second panel for accuracy changes. The comparison heatmap includes baselines, completed V11 global-half runs and the three V12 modes. V11 and V12 use different precision policies and storage amounts, so the heatmap compares task accuracy without implying an equal-storage experiment.

## 8. Execution and validation

From the repository root, a single-task example is:

```bash
python run_reasoning.py --mode stripv12_activation \
  --task_name arcc --model_name_or_path Qwen/Qwen3-4B \
  --cache_dir /workspace/P78123011/cache --seed 25252 \
  --stripv12_run v12-v5_global_thirds_example \
  --stripv12_samples 16 --per_device_eval_batch_size 1
```

Use `stripv12_semantic` or `stripv12_sensitivity` for the other variants. `--stripv12_run` selects the run identifier; `V12_RUN` supplies a fallback, followed by an automatically generated timestamp. Explicit output/log directories remain supported. Use a new identifier to retain repeated runs separately.

The GPU0 launcher is `cmd/stripv12_reasoning/precision_stages_all_models_gpu0.sh`. It runs the three 4B variants concurrently, waits for completion, then runs the 8B and 14B variants sequentially. Every variant processes all eight datasets.

Tests in `tests/test_stripv12.py` cover quantization, sensitivity calculations, complete-model stages, sample counts, bias preservation, prediction files, plots and nested global equal-thirds selection. They include a case in which local precision shares differ while global counts remain fixed. Tests validate implementation behavior; experimental scores must be read from the corresponding completed run.

## 9. Historical revisions

| Revision | Allocation and evaluation |
|---|---|
| Initial one-shot | Dense-INT4 byte budget, INT2/4/8/BF16, final evaluation |
| Progressive layerwise / operation-score v2 | Layer-wise calibration or projection-level reporting under local storage budgets |
| Precision stages v3 | Fixed teacher allocation, whole-model 16→8→4→2 stages, dense-INT4 storage constraint |
| Global quarters v4 | Global equal BF16/INT8/INT4/INT2 counts, nested downgrades, no storage cap |
| **v12-v5, current** | **Global equal BF16/INT8/INT4 counts, 16→8→4 stages, INT2 disabled, no storage cap** |

The earlier per-projection equal-quarter implementation was superseded. It is not the current global allocation policy. Historical run directories retain their own metadata and should be compared by revision.

[Revision index](revision_index.md) · [Previous](ver12.6.md)

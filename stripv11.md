# STRIPv11: two complete small MLPs, one BF16 and one INT4

**Current implementation:** split each original MLP into two complete, independent narrow MLPs. Their intermediate widths sum to the original width. One branch has BF16 Gate/Up/Down weights; the other has **all three Gate/Up/Down weight matrices packed in 4-bit**. Both branches receive the same input, and their outputs are added.

This replaces the previous low-rank-factor prototype. SVD is now used only to select the channel partition, not to replace Up/Down with low-rank factors. Old runs named `stripv11_mlp_only_*` belong to the superseded prototype. Current globally budgeted runs use `stripv11_two_mlps_global_half_*`; do not combine their measurements.

## 1. Exact shape and capacity contract

For hidden size \(d\) and original intermediate width \(m\), choose a nonempty proper subset \(J_4\) of intermediate channels. Let \(J_{16}\) be its complement:

$$J_4\cap J_{16}=\varnothing,\qquad J_4\cup J_{16}=\{0,\ldots,m-1\},$$

$$m_4=|J_4|,\quad m_{16}=|J_{16}|,\qquad \boxed{m_4+m_{16}=m}.$$

Weights use PyTorch's output-by-input convention:

| Matrix | Original | BF16 branch | INT4 branch |
|---|---|---|---|
| Gate | \(m\times d\) | \(m_{16}\times d\) | \(m_4\times d\) |
| Up | \(m\times d\) | \(m_{16}\times d\) | \(m_4\times d\) |
| Down | \(d\times m\) | \(d\times m_{16}\) | \(d\times m_4\) |

The two branches contain exactly the original number of logical projection weights:

$$3dm_{16}+3dm_4=3dm.$$

No channels are pruned. There is no shared full-width gate or reconstructed full-width Up activation in deployment. Each branch runs its own narrower Gate, Up, activation/product and Down.

```text
                   ┌─ BF16 small MLP ────────────────────┐
x [B,T,d] ──────────┤  Gate/Up: d → m16; Down: m16 → d    ├── sum ── y [B,T,d]
                   └────────────────────────────────────┘    ↑
                   ┌─ INT4 small MLP ────────────────────┐    │
x [B,T,d] ──────────┤  Gate/Up: d → m4; Down: m4 → d      ├────┘
                   └────────────────────────────────────┘
                             m16 + m4 = m
```

Example for Qwen3-4B: \(d=2560,m=9728\). A candidate with \(m_4=2432\) has a BF16 branch of width 7296 and an INT4 branch of width 2432. Both are complete MLPs, and their widths sum to 9728. This is an example shape, not a claim that the candidate has passed evaluation.

## 2. Equality before quantization

For \(b\in\{4,16\}\), slice matching Gate/Up rows and Down columns:

$$f_b(x)=W_d[:,J_b]\left[\operatorname{SiLU}(W_g[J_b,:]x)\odot W_u[J_b,:]x\right].$$

Before quantization,

$$\boxed{f(x)=f_{16}(x)+f_4(x)}$$

for every input in exact arithmetic. A full-model-compatible FP32 reconstruction check verifies this partition before quantization. Floating-point summation order may cause small numerical differences; bitwise equality is not promised.

If biases exist, Gate/Up biases are sliced with their channels, and the original Down bias is added **once** after summing the branches. The target Qwen FFNs are bias-free.

Quantizing one branch introduces approximation:

$$\widetilde f(x)=f_{16}(x)+\widehat f_4(x).$$

Equal logical capacity does not imply identical output after INT4 quantization. That error is measured separately. A runtime INT4 branch never silently falls back to BF16.

## 3. SVD determines which channels enter the INT4 branch

Keep the existing formatting-token measurements: exact newline/colon token IDs and an explicit stopword list. Original prompt text, datasets and source splits are unchanged. Calibration captures real contextual inputs and gated activations from the original training-side guide pool.

First identify formatting-associated SVD components using static embedding enrichment and contextual component magnitudes. Then map those components onto intermediate channels. With

$$W_u=U_u\Sigma_uV_u^T,\qquad W_d=U_d\Sigma_dV_d^T,$$

and the selected component-prior sets \(F_u,F_d\), compute channel association fractions

$$a_j^u=\frac{\sum_{i\in F_u}\sigma_{u,i}^2U_u[j,i]^2}{\sum_i\sigma_{u,i}^2U_u[j,i]^2+\epsilon},$$

$$a_j^d=\frac{\sum_{i\in F_d}\sigma_{d,i}^2V_d[j,i]^2}{\sum_i\sigma_{d,i}^2V_d[j,i]^2+\epsilon}.$$

The contextual contribution proxy uses the actual neuron activation

$$z_j(x_t)=\operatorname{SiLU}(w_{g,j}^Tx_t)(w_{u,j}^Tx_t),$$

$$E_{j,F}=\mathbb E_{t\in F}\left[\|W_d[:,j]\|_2^2z_j(x_t)^2\right].$$

The current ranking is \(s_j=\tfrac12(a_j^u+a_j^d)E_{j,F}\). Select the top \(m_4\) channels for INT4; every other channel goes to BF16. This is a category-associated proposal score, not proof of exclusive semantic ownership or quantization safety. If no formatting signal is supported, the fallback ranking uses overall contextual contribution and explicitly records that category support was absent.

The SVD components themselves are **not removed**. Splitting rows/columns assigns every original neuron exactly once. Up/Down component IDs need not match, and no arbitrary rotation is pushed through SiLU.

## 4. Precision and search

The INT4 branch quantizes **Gate, Up and Down**, using signed symmetric groupwise W4 packing, two weights per byte. The BF16 branch keeps original BF16 coefficients. Activations remain BF16: this is W4A16 for the INT4 branch, not 4-bit activation arithmetic. Scale metadata uses FP32 and is included in storage accounting.

The INT4 channel budget is **50% over all MLP layers combined**:

$$\boxed{\sum_\ell k_\ell=\frac12\sum_\ell m_\ell.}$$

Individual layers need not use 50%. Before changing any MLP, one pass of the original guide inputs captures all layers. For each layer, compute a scale-normalized signal

$$w_\ell=\frac{\sum_j a_{\ell j}E_{\ell j,F}}{\sum_j E_{\ell j,F}+\sum_j E_{\ell j,all}+\epsilon},\qquad
 a_{\ell j}=\tfrac12(a^u_{\ell j}+a^d_{\ell j}).$$

Larger signals receive more INT4 channels through bounded proportional allocation, \(k_\ell=\operatorname{clip}(\tau w_\ell,k_{min,\ell},m_\ell-k_{min,\ell})\), with the common multiplier chosen to satisfy the total budget. Integer apportionment preserves the exact sum. The allocator uses quantization-group units when feasible and individual channels otherwise. Zero-signal layers still have nonempty branches; if all signals are unsupported, allocation falls back to uniform weights and records that fact.

For the target models, the default group size is 64 and the exact INT4 totals are:

| Model | Total intermediate channels across layers | Global INT4 channels | Global BF16 channels |
|---|---:|---:|---:|
| Qwen3-4B | 350208 | 175104 | 175104 |
| Qwen3-8B | 442368 | 221184 | 221184 |
| Qwen3-14B | 696320 | 348160 | 348160 |

The original guide pool sets the initial allocation in `global_int4_allocation.json/csv` and the initial plot. Each layer refreshes neuron rankings using the converted prefix. If both clips fail, retry with about 25% fewer INT4 channels, rounded down to the allocation unit and bounded by the minimum feasible width. Reallocate the remaining budget over later layers using their original priorities. Accepted layers stay fixed. The last layer must meet the remaining budget exactly. If all widths miss the quality thresholds, use the best available split. No evaluation-split metrics drive retries.

`adaptive_allocation.json` tracks the latest widths in processing order. Only the first `completed_layers` entries are applied. Per-layer `trials.json` records retries.

For each candidate width, search evaluates clipping values 1.0 and 0.99 on the existing training-side search pool. Verification uses the existing verification pool. Validated candidates must save actual registered tensor bytes and meet original-teacher cumulative accuracy/KL limits and local quantized-MLP error limits. The original test split is used only for reporting.

If no split meets the quality thresholds, rank all finite, storage-saving trials by highest search accuracy, then lowest search KL, then lowest local MLP error. Apply the first with finite verification metrics and its corresponding remaining allocation. Record `selection_mode=best_effort`, the rejection reason and `passed_thresholds=false`. The final metrics list `best_effort_layers`. Structural errors and absence of usable candidates still stop the run.

Ignoring scale/padding metadata, per-layer weight bytes are approximately

$$B\approx 2(3dm_{16})+\tfrac12(3dm_4).$$

The code counts real packed buffers, scales and remaining BF16 weights. Packed W4 execution currently dequantizes for GEMM; this is a reference implementation, not a fused INT4 speedup claim.

## 5. Code, invariants and outputs

- `stripv11_layers.py`: `SplitPrecisionMLP` contains `bf16_mlp` and `int4_mlp`. Each is a `SmallMLP` with its own Gate/Up/Down.
- `stripv11_select.py`: SVD-component priors, mapping to neuron scores, and original-token calibration.
- `stripv11_runtime.py`: partition reconstruction, strict BF16/INT4 candidates, search/verification, complete evaluation and shape records.
- `tests/test_stripv11.py`: pre-quantization reconstruction, equal capacity, disjoint/full channel coverage, all three INT4 matrices, BF16 storage, failure behavior, unchanged attention and zero training/checkpoint writes.

For each completed layer, `partition.json` records:

- `int4_width`, `bf16_width`, `original_width`, satisfying exact width conservation.
- Both channel-ID sets, covering every original channel once.
- All six logical matrix shapes and INT4 packed-buffer shapes.
- Equal original/partitioned logical weight counts and pre-quantization reconstruction error.

The original `direction_scores.csv` is a SVD prior diagnostic. `neuron_scores.csv` records the actual channel-selection scores. `trials.json` separates INT4 quantization error and acceptance from the exact partition. The final metrics also record and verify the exact global INT4 budget.

This version is reasoning-only, training-free and MLP-only. Attention, embeddings, norms and the LM head are unchanged. No LoRA, soft-prompt training, optimizer, model checkpoint or adapter checkpoint is used.

```text
logs/stripv11/<model>/<dataset>/<run>/
outputs/stripv11/<model>/backbone/<dataset>/r32/seed_25252/<run>/
```

`r32` is a legacy directory label and does not indicate LoRA or a low-rank MLP. The two standard figures, complete evaluation scores, per-layer raw data and English report are retained. The projection-scope figure includes Gate/Up/Down, with one third of each original matrix type per visited layer; it is not the BF16/INT4 width-share chart.

```bash
TASKS=arcc bash cmd/stripv11_reasoning/qwen3_4b.sh

MODEL_NAME_OR_PATH=Qwen/Qwen3-8B TASKS=arcc \
  bash cmd/stripv11_reasoning/qwen3_4b.sh \
  --stripv11_global_int4_fraction 0.5
```

Use `cmd/stripv11_reasoning/qwen3_4b_8b_14b_gpu1.sh` for the sequential **4B → 8B → 14B** reasoning batch, running all eight datasets for each model. Keep original dataset/model definitions and report actual INT4 branch sizes and quality rather than claiming compression from nominal precision alone.

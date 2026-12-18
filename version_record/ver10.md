# STRIPv10 — Folded LoRA INT8+ Quantization

> Historical subversions: [v10.1–v10.1](revision_index.md#v10). This base document retains its original scope; related branches are recorded separately.

**Project** MediaTek_2026_LoRA  
**更新日期** 2026-12-03  
**方法來源** GEPQ `ver8-INT8+` 的完整維度版本，採用 M2–M8。  
**流程** BF16 LoRA fit → 合併 LoRA → 校準 Gate／Up／Down → Attention INT8 → token embedding INT8 → 最終評估。  
**剪枝與 recovery 設定** Attention pruning 停用、FFN pruning 停用、recovery steps 為 0。

## 1. 方法與精度

STRIPv10 保留全部 Attention projection 維度與 FFN intermediate channels，以 per-output-row symmetric INT8 表示權重。兩個 signed INT8 打包成一個 INT16 word，每個輸出 row 另存 FP32 scale。推論使用 BF16 activation、BF16 dot／GEMM 與 FP32 accumulation。

訓練時在 Q／K／V／O／Up／Down 加入普通 LoRA。離線壓縮先將各 adapter 合併到完整權重，再選擇 clipping 與量化。Gate 沿用 plain Linear 參與 fit，壓縮時一併轉成 INT8。原始 FFN 的完整 BF16 輸出提供校準目標。

| 元件 | Fit 階段 | 壓縮後持久儲存 | 推論計算 |
|---|---|---|---|
| Q／K／V／O | BF16 backbone + LoRA | 合併權重的 INT8 pairs + FP32 row scales | BF16 operands、FP32 accumulation |
| Up／Down | BF16 backbone + LoRA | 合併權重的 INT8 pairs + FP32 row scales | BF16 operands、FP32 accumulation |
| Gate | BF16 plain Linear | INT8 pairs + FP32 row scales | BF16 operands、FP32 accumulation |
| Token embedding | BF16 table | INT8 pairs + FP32 scales，每個 vocabulary row 一個 | Gather 後解碼成 BF16 |
| Norm／QK norm | BF16 parameters | BF16 parameters | 沿用模型實作 |
| Untied LM head／分類 head | BF16，分類 head 參與 fit | BF16 | 沿用模型實作 |
| 與 embedding 綁定的 LM head | 共用 BF16 embedding weight | 共用 packed embedding words 與 scales | PackedLinear |

Bias 若存在，保留原 dtype。Residual、activation function、position encoding 與 Attention 結構沿用模型。

實作接受 rank 16 或 32，target modules 固定為 Q／K／V／O／Up／Down。模型須提供完整的 `q_proj`、`k_proj`、`v_proj`、`o_proj`，以及具有 `gate_proj`、`up_proj`、`down_proj`、`act_fn` 的 gated FFN。已使用 Llama-3-8B 與 Qwen3-8B 入口驗證這種結構。

## 2. INT8 量化與 INT16 packing

對權重矩陣 \(W\in\mathbb R^{N\times K}\)，定義第 \(i\) 個輸出 row 的最大絕對值 \(a_i\)，以及 clipping ratio \(c\)。

$$
a_i=\max_j|W_{ij}|,\qquad
s_i=\frac{ca_i}{127},
$$

$$
q_{ij}=\operatorname{clamp}\left(
\operatorname{round}\left(\frac{W_{ij}}{s_i}\right),-127,127\right),
\qquad \widehat W_{ij}=s_iq_{ij}.
$$

`quantize()` 使用 FP32 計算 row maximum、scale 與 rounding。量化值存成 `torch.int8`。Scale 為零時使用 1，讓全零 row 解碼後仍為零。`torch.round` 使用 nearest-even rounding。

每對 \((q_0,q_1)\) 的位元儲存為

$$
\operatorname{word}=
(q_0\mathbin{\&}255)\;|\;((q_1\mathbin{\&}255)\ll8).
$$

| Bits | 內容 |
|---|---|
| 0–7 | \(q_0\) 的 signed INT8 two's-complement bits |
| 8–15 | \(q_1\) 的 signed INT8 two's-complement bits |

Word 使用 `torch.int16` buffer。解碼時將低 byte 與高 byte 分別 sign-extend 回 INT8，再乘上對應 row scale。`pack`／`unpack` 對已量化的整數值可精確往返。

### 配對方向

令 \(D\) 為 hidden size、\(F\) 為 FFN intermediate width。Attention 的單個 projection shape 記為 \([N,K]\)，embedding shape 記為 \([V,D]\)。

| 元件 | Axis | 配對內容 | Words shape | Scale shape |
|---|---|---|---|---|
| Gate／Up | 0 | 相鄰輸出 rows | `[ceil(F/2), D]` | `[F]` |
| Down | 1 | 相鄰輸入 columns | `[D, ceil(F/2)]` | `[D]` |
| Q／K／V／O | 0 | 相鄰輸出 rows | `[ceil(N/2), K]` | `[N]` |
| Embedding | 1 | 同一 vocabulary row 的相鄰 columns | `[V, ceil(D/2)]` | `[V]` |

Axis 0 的兩個值分別使用各自輸出 row 的 scale。Axis 1 的兩個值使用同一輸出 row 的 scale。配對方向的最後一維若為奇數，儲存時補零，計算時依原始 shape 裁切或 mask。

來源與實作見 GEPQ 方法文件（原路徑 `../../GEPQ/ver8_INT8plus.md`，目前 workspace 未提供） 與 [stripv10_packed.py](../methods/stripv10/stripv10_packed.py)。

## 3. LoRA 合併與完整 FFN 輸出

以下使用 column-vector 記號並保留 bias。對普通 LoRA projection，令

$$
W'=W_0+\lambda BA,\qquad \lambda=\alpha/r.
$$

在實數算術下，有

$$
W_0x+\lambda B(Ax)=W'x.
$$

Fit 期間由 repo LoRA 計算 adapter contribution，壓縮後以 \(W'\) 的量化版本提供整個 projection。合併、量化與 BF16 捨入決定實際浮點差異。

Up／Down 在 FP32 中形成 \(W'\)，直接對此 FP32 矩陣選 clip 與量化。Attention 則先將 FP32 合併矩陣轉回原 BF16 weight dtype，再對該 BF16 矩陣選 clip 與量化。這兩種順序依照來源 GEPQ 的實作保留。

原始 gated FFN 為

$$
g=\phi(Gx+b_G),\qquad u=U'x+b_U,
\qquad h=g\odot u,\qquad y=D'h+b_D,
$$

其中 \(\phi\) 為模型的 `act_fn`，Llama／Qwen3 使用 SiLU。量化後執行

$$
\widehat g=\phi(\widehat Gx+b_G),\qquad
\widehat u=\widehat Ux+b_U,
$$

$$
\widehat h=\widehat g\odot\widehat u,\qquad
\widehat y=\widehat D\widehat h+b_D.
$$

所有 \(F\) 個 intermediate channels 均參與相乘與 Down reduction。對 Axis 1 的 Down 配對，完整求和可寫為

$$
\widehat y_i-b_{D,i}=
\sum_p\left(
\widehat D_{i,2p}\widehat h_{2p}+
\widehat D_{i,2p+1}\widehat h_{2p+1}\right).
$$

對奇數 \(F\)，最後補零 lane 的貢獻為零。因此 pairing 保留量化矩陣的完整 channel 求和，原始輸出的近似由量化與浮點誤差決定。

### 量化與輸出誤差

令 \(\overline W_{ij}=\operatorname{clip}(W_{ij},-ca_i,ca_i)\)。忽略浮點捨入時，單個量化值滿足

$$
|\widehat W_{ij}-W_{ij}|
\le |W_{ij}-\overline W_{ij}|+\frac{s_i}{2}.
$$

兩項分別代表 clipping 誤差與整數 rounding 誤差。BF16 dequantization 和 GEMM 另帶來浮點誤差。

對完整 FFN，定義

$$
E_G=\widehat G-G,\quad E_U=\widehat U-U',\quad E_D=\widehat D-D',
\quad \Delta g=\widehat g-g,\quad \Delta h=\widehat h-h.
$$

在固定相同輸入與 bias 的實數算術下，

$$
\Delta h=\Delta g\odot u+\widehat g\odot(E_Ux),
$$

$$
\widehat y-y=D'\Delta h+E_Dh+E_D\Delta h.
$$

SiLU 可取 Lipschitz 上界 \(L=1+e^{-1}\)，得到

$$
\|\Delta h\|_2\le
L\|E_Gx\|_2\|u\|_\infty+
\|\widehat g\|_\infty\|E_Ux\|_2,
$$

$$
\|\widehat y-y\|_2\le
(\|D'\|_2+\|E_D\|_2)\|\Delta h\|_2+
\|E_D\|_2\|h\|_2.
$$

這個關係說明 Gate、Up、Down 的量化誤差如何傳到完整輸出，也提供以完整 FFN-output error 選 clipping 的依據。校準目標採用實際 BF16 forward，包含 fit 後 adapter contribution 和浮點捨入。上述推導描述固定 FFN 輸入下的局部誤差，Attention 與前層量化後的輸入變化由最終模型評估衡量。

## 4. 離線校準順序

Runtime 先評估 `bf16_baseline`，再從 guide 收集每個 block 的原始 FFN inputs 與 outputs。僅抽取非 padding tokens，固定 seed，每層最多保留 `stripv10_calibration_tokens` 個 tokens。全部 block 的 teacher records 在替換權重前收集完成。

Clipping grid 為

$$
\mathcal C=\{1.0,0.995,0.99,0.98,0.95\}.
$$

對 guide 輸出目標 \(Y\)，採用

$$
\operatorname{NMSE}(\widehat Y,Y)=
\frac{\sum|\widehat Y-Y|^2}{\max(\sum|Y|^2,10^{-30})}.
$$

| 順序 | 對象 | 選擇方式 |
|---|---|---|
| 1 | Folded Up／Down | 固定原始 BF16 Gate，搜尋 \(5\times5\) 組 clipping，最小化完整 FFN NMSE |
| 2 | Gate | 固定已安裝的 packed Up／Down，搜尋 5 個 clipping，最小化完整 FFN NMSE |
| 3 | Q／K／V／O | 各 projection 搜尋 5 個 clipping，最小化反量化權重與 BF16 folded weight 的 squared error |
| 4 | Token embedding | 使用 clip 1.0，逐 vocabulary row 量化 |
| 5 | 完整模型 | 執行 `int8plus_final` 評估與壓縮統計 |

Up／Down 誤差相同時先取較大的 Up clip，再取較大的 Down clip。Gate 與 Attention 誤差相同時取較大的 clip。Up／Down 使用 reference dequantized BF16 linear 搜尋，Gate 搜尋使用已安裝 packed Up／Down 的實際 backend。

這個流程是先選 Up／Down、再選 Gate 的 coordinate calibration，每層評估 25 組 Up／Down 與 5 個 Gate 候選。FFN clipping 使用 guide 的完整輸出誤差，Attention clipping 使用權重誤差。

### 資料切分

Reasoning 入口從 training split 保留 guide 16 筆與 search 512 筆，其餘用於 LoRA fit。Official evaluation 使用原任務的 evaluation split。Runtime 的 search loader 目前提供樣本數紀錄，clipping 選擇使用 guide records。

Generation 入口也保留 guide／search／fit。小型 training split 會依 shared runner 規則縮小 search，確保 fit 保有資料。固定 guide size 為 \(g\)、可用訓練資料為 \(n\) 時，目前使用

$$
\text{search size}=\min\left(\text{requested search size},\lfloor n/2\rfloor-g\right),
$$

並要求結果大於零。Generation 在切分後檢查各 pool 的 prompt identity 互斥。Official labels 用於任務評估，校準決策依據上述 guide NMSE 或 Attention weight error。

實作見 [stripv10_runtime.py](../methods/stripv10/stripv10_runtime.py)、[run_reasoning.py](../run_reasoning.py) 與 [strip_generation_common.py](../core/strip_generation_common.py)。

## 5. 推論的兩種 kernel 路徑

令輸入 reshape 後為 \(X\in\mathbb R^{M\times K}\)，其中 \(M\) 是 batch 與 token 維度乘積。

### M 大於 16

1. Triton 從 INT16 words 解出全部 INT8 lanes。
2. 使用 FP32 row scale dequantize，捨入成暫時的 BF16 dense weight。
3. 呼叫 `F.linear` 使用完整矩陣乘法。
4. 釋放該 projection 的暫時權重。

持久儲存保持 packed INT8，forward 的 peak memory 包含當下 projection 的 BF16 dense weight。此路徑的權重捨入順序與 `reference_linear` 對齊。

### M 為 1–16

使用 fused Triton kernel。Axis 0 一次讀取 word 的兩個 lanes，以兩個 accumulator 計算兩個輸出 rows。Axis 1 將兩個 lanes interleave 回輸入 tile，採 split-K 8，最後將 FP32 partial outputs 相加。INT8 值先轉成 BF16 dot operands，FP32 累加後乘 row scale，加 bias 並轉回 BF16。

$$
\widehat Y_{mi}\approx
\operatorname{BF16}\left(s_i\sum_j X_{mj}q_{ij}+b_i\right).
$$

小 token 路徑將 scale 乘在 accumulator 上，大 token 路徑先將每個 scaled weight 捨入成 BF16，因此兩者具有不同的浮點捨入順序。實際 kernel 包含 K tiles 的迴圈、lane 解碼、scale 乘法與暫存操作。

Embedding 先 gather 被選中的 packed vocabulary rows，再解碼這些 rows 並乘 scale。Tied LM head 透過 `PackedEmbedding.tied_linear()` 共用 words 與 scales。

`auto` backend 在可用 Triton 且 CUDA capability 至少為 8 時選 Triton，其餘使用 PyTorch reference。實作見 [stripv10_triton.py](../methods/stripv10/stripv10_triton.py) 與 [stripv10_packed.py](../methods/stripv10/stripv10_packed.py)。

## 6. Backward 與參數更新

正常流程的 gradient updates 發生在 BF16 fit 階段。Backbone 權重 frozen，Q／K／V／O／Up／Down 的 LoRA A、B 參與更新，reasoning 的分類 `score` head 同時參與更新。

對單一 projection \(z=W_0x+\lambda BAx\)，令 \(\delta_z=\partial\mathcal L/\partial z\)，則

$$
\nabla_B\mathcal L=\lambda\delta_z(Ax)^T,
\qquad
\nabla_A\mathcal L=\lambda B^T\delta_zx^T,
$$

$$
\delta_x=(W_0+\lambda BA)^T\delta_z.
$$

實際 PyTorch autograd 對 batch／tokens 聚合梯度，並依各算子的 dtype 執行。Repo 目前透過每次 forward 建立 \(\Delta W=\lambda BA\)，再計算 `F.linear(x, delta_weight)`，因此 fit 的運算與暫存成本包含 dense delta-weight materialization。

Fit 結束後，`runtime.run()` 呼叫 `model.eval().requires_grad_(False)`，以 `torch.no_grad()` 執行合併、clip search、packing 與評估。Packed words、row scales 和 bias 存成 frozen buffers，合併後 projection 直接提供 adapter 的貢獻。Recovery updates 為 0。

`PackedLinear.forward()` 也提供 frozen layer 的輸入梯度支援。當 autograd 啟用且輸入 `x.requires_grad=True` 時，使用 PyTorch reference forward，令 \(\delta_x=\widehat W^T\delta_y\)。整數 weights 與 scales 固定，梯度經由 BF16 dequantized weight 傳回輸入。正常部署使用上述 inference kernels，正常訓練流程在量化前更新 LoRA。

參數更新與 frozen-buffer 輸入梯度均由各自階段的 autograd graph 處理。離線 `round`、clipping 與 packing 的選擇固定，因此目前流程採直接校準。

來源見 [fisher_runtime.py](../core/fisher_runtime.py)、[repo LoRA](../models/lora_layer.py) 與 [stripv10_packed.py](../methods/stripv10/stripv10_packed.py)。

## 7. 記憶體成本

對 \([N,K]\) 權重，忽略 bias 時，packed Linear 的持久儲存量為

$$
B_{\mathrm{axis0}}=2\lceil N/2\rceil K+4N,\qquad
B_{\mathrm{axis1}}=2N\lceil K/2\rceil+4N.
$$

第一項是 INT16 words，第二項是 FP32 row scales。原 BF16 權重為 \(2NK\) bytes。偶數配對維度時，packed payload 為 \(NK\) bytes，額外加上 \(4N\) bytes scales。完整模型還包含 BF16 heads、norm、bias、KV cache、activations 與 forward 暫存。

在 \(F\) 為偶數時，Gate／Up／Down 的合計儲存為

$$
B_{\rm FFN}=3DF+4(2F+D)\ \text{bytes},
$$

原 BF16 FFN 的三個矩陣為 \(6DF\) bytes。LoRA 合併後，部署模型的各 projection 由單一 folded matrix 表示。

Runtime 記錄 persistent weight bytes 與 benchmark peak allocated bytes。Overhead suite 另外保存 baseline allocated、incremental peak、reserved、gradient、optimizer state、saved tensors 與 module storage。邏輯權重數、持久儲存 bytes、PyTorch peak allocated 各自對應不同的資源量。

## 8. 啟動設定與結果目錄

`ver10.sh` 預設執行 reasoning，帶入 `generation` 可切換到 NLG。兩種標準入口都會接續執行離線 INT8+ 壓縮與最終評估。

| 項目 | Reasoning launcher | Generation launcher |
|---|---|---|
| 預設模型 | Meta-Llama-3-8B | Meta-Llama-3-8B |
| LoRA rank／alpha | 32／64 | 16／64 |
| Seed | 25252 | 25252 |
| Dtype | BF16 | BF16 |
| 任務 | ARCC、ARCE、BoolQ、HellaSwag、OBQA、PIQA、SIQA、WinoGrande | Natural Questions、GSM8K、MBPP |
| Fit 設定 | 每個 task 使用 launcher 的 lr、epochs、batch size | 2000 updates、lr 2e-4、gradient accumulation 8 |
| 預設終端輸出 | 精簡 scores | 精簡 scores |

```bash
# Llama reasoning
GPU_ID=1 TASKS=arcc bash ver10.sh

# Qwen3-8B reasoning
GPU_ID=1 bash cmd/stripv10_reasoning/qwen3_8b.sh

# Llama NLG
GPU_ID=2 TASKS="natural_question gsm8k mbpp" bash ver10.sh generation

# 完整 logging 與 predictions
GPU_ID=1 TASKS=arcc STRIP_SCORES_ONLY=0 bash ver10.sh
```

Qwen3 launcher 使用模型 ID `Qwen/Qwen3-8B`，預設模型快取為 `/workspace/P78123011/cache`，可用 `QWEN3_MODEL_CACHE` 覆寫。共用 launcher 讀取本機資料集快取，啟動時使用 offline 模式。執行前需具備對應模型與資料集檔案。

| Runtime flag | 預設 |
|---|---|
| `--stripv10_guide_samples` | 16 |
| `--stripv10_search_samples` | 512 |
| `--stripv10_calibration_tokens` | 2048 |
| `--stripv10_backend` | `auto`，可選 `reference`／`triton` |
| `--stripv10_scores_only` | 由 launcher 的 `STRIP_SCORES_ONLY` 控制 |

結果依模型 ID 分資料夾。Hugging Face ID 中的 `/` 轉成 `--`。

```text
logs/stripv10/Qwen--Qwen3-8B/<task>/<run_id>/logging_stripv10.log
outputs/stripv10/Qwen--Qwen3-8B/backbone/<task>/r32/seed_25252/<run_id>/

logs/stripv10/meta-llama--Meta-Llama-3-8B/generation/<task>/<run_id>/
outputs/stripv10/meta-llama--Meta-Llama-3-8B/generation/<task>/r16/seed_25252/<run_id>/
```

評估 phase 依序包含 fit 期間的 `fit`、壓縮前 `bf16_baseline`、壓縮後 `int8plus_final`，以及 `compression` event。`stripv10_metrics.json` 保存最終數據、兩次模型評估、逐層 clipping、校準 NMSE、backend、packing 與 tied-embedding 設定。完整輸出模式另寫 `predictions.json`。目前壓縮 runtime 的檔案輸出為這些 metrics／prediction artifacts，packed tensors 註冊在執行中模型的 buffers 與 `state_dict`。

入口見 [ver10.sh](../ver10.sh)、[Qwen3 launcher](../cmd/stripv10_reasoning/qwen3_8b.sh)、[reasoning 共用設定](../cmd/common/strip_reasoning.sh)、[generation 共用設定](../cmd/common/strip_generation.sh) 與 [模型目錄規則](../cmd/common/result_paths.sh)。

## 9. 已有實驗紀錄

### Qwen3-8B reasoning

以下紀錄使用 rank 32、alpha 64、seed 25252。`bf16_baseline` 為同一次 ver10 fit 完成後、壓縮前的模型，`int8plus_final` 為接續壓縮後的模型。數據以 accuracy 百分比表示，差值單位為 percentage points。

Run ID 為 `stripv10_qwen3_8b_reasoning_bf16_r32_int8plus_no_pruning_20261202_204333_3221083`。

| 任務 | BF16 baseline % | INT8+ final % | 差值 pp |
|---|---|---|---|
| ARC-Challenge | 91.126 | 90.956 | -0.171 |
| ARC-Easy | 97.138 | 97.222 | +0.084 |
| BoolQ | 74.067 | 74.495 | +0.428 |
| HellaSwag | 95.310 | 95.330 | +0.020 |
| OpenBookQA | 92.600 | 93.000 | +0.400 |
| PIQA | 90.207 | 90.044 | -0.163 |
| SIQA | 81.474 | 81.883 | +0.409 |
| WinoGrande | 89.740 | 89.582 | -0.158 |

原始逐任務紀錄包含資料切分後的訓練結果。此表的比較依據是同一次 run 的壓縮前後評估。數據來源為各任務的 `stripv10_metrics.json`。 [Qwen3 reasoning 輸出目錄](../outputs/stripv10/Qwen--Qwen3-8B/backbone)

### Llama-3-8B overhead

GPU1 NVIDIA A100 80GB PCIe，BF16 activations、SDPA、eager execution。使用 pretrained 權重、fresh zero-B LoRA 與 synthetic tokens，rank 16 與 NLG 設定對齊。下表為 B=1、prefill S=512，以及 decode context=512 的數據。

| 方法 | 持久模型儲存 GiB | 推論 peak GiB | Prefill GPU median ms | Decode median ms/token |
|---|---|---|---|---|
| 原始 BF16 | 14.958 | 15.092 | 52.314 | 20.014 |
| Repo BF16 LoRA r16 | 15.018 | 15.288 | 98.727 | 46.997 |
| MLP-only INT8 folded | 9.711 | 9.872 | 63.958 | 28.613 |
| STRIPv10 INT8+ | 7.974 | 8.134 | 66.609 | 37.457 |

相較原始 BF16，此次 v10 持久儲存減少約 46.7%，prefill latency 增加約 27.3%，decode latency 增加約 87.2%。完整矩陣維度使 logical dense GEMM FLOPs 保持相同，latency 包含 unpack、BF16 GEMM／dot、scale、split-K 與 kernel launch 成本。

全部 32 層的 synthetic guide 校準與壓縮約 14.8 秒，guide 使用 16×128 tokens，每層保留 2048 tokens。此時間包含 FFN targets capture、FFN clipping、Attention 與 embedding 量化。實際任務的 guide length 與資料會影響校準成本。

逐模組與 Attention／MLP／Norm 的 forward／backward FLOPs、memory、latency、CUDA traces、訓練與 optimizer state 量測已保存。 [完整 overhead 報告](../logs/stripv10/meta-llama--Meta-Llama-3-8B/overhead/overhead_report.md)

## 10. 實作檔案與驗證

| 檔案 | 職責 |
|---|---|
| `stripv10_packed.py` | INT8 量化、INT16 packing、PyTorch reference、PackedLinear、PackedEmbedding |
| `stripv10_triton.py` | 小 token fused kernels、大 token unpack kernel 與 GEMM dispatch |
| `stripv10_runtime.py` | LoRA 合併、guide capture、clip search、模組替換、評估與 metrics |
| `stripv10_generation.py` | Generation fit 與壓縮 runtime 入口 |
| `ver10.sh` | Reasoning／generation shell 入口 |
| `tests/test_stripv10.py` | 格式、梯度、完整模型與 kernel 正確性檢查 |

現有測試涵蓋全部 65,536 種 INT16 patterns 的 byte round-trip、奇數 shape、量化 rounding bound、frozen Linear 輸入梯度、embedding gather、tied-head storage、非零 LoRA folding、完整模型壓縮、正常 reasoning／generation 訓練入口，以及小／大 token Triton 數值。

```bash
PYTHONPATH=. /dataspace/P78123011/miniconda3/envs/py31014/bin/python \
    -m unittest discover -s tests -p test_stripv10.py
```

CUDA 測試使用執行環境可見的 GPU，CPU 環境會跳過 CUDA cases。測試程式位於 [tests/test_stripv10.py](../tests/test_stripv10.py)。

# STRIPv9 — Shared-Exponent Gate / Up / Down Quantization

> Historical subversions: [v9.1–v9.2](revision_index.md#v9). This base document retains its original scope; related branches are recorded separately.

**Project** MediaTek_2026_LoRA

**狀態** 標準 reasoning／generation 入口在 BF16 LoRA 訓練與評估後直接結束，使用完整 training split。共享 exponent reference、Triton kernel、三個 FFN projection 的校準與 recovery 保留為可直接呼叫的實作，完整任務與 overhead 待 benchmark 驗證。

## 1. 方法範圍

v9 將 FFN 的 Gate、Up、Down backbone 同時轉為共享 exponent 的配對格式。每個 16-bit word 儲存兩個 signed 5-bit magnitude 和一個共同的 4-bit exponent。Attention 使用完整 BF16 projections，FFN intermediate width 維持完整。

訓練時沿用 Q/K/V/O/Up/Down 的標準 LoRA。Gate backbone 量化，Gate 使用既有的 plain Linear 結構。量化後 recovery 預設更新 Up／Down 的原有 LoRA，也支援新增 Up／Down recovery adapter。

此格式透過自訂 kernel 取出數值、乘回 scale，再使用 BF16 dot 與 FP32 accumulation。Reference 提供矩陣操作介面，底層 inference kernel 仍包含 tile 迴圈與位元解碼。實作保留兩個權重的獨立通道貢獻。

## 2. 16-bit word 定義

以 LSB 為 bit 0，位元配置如下。

| Bits | 欄位 | 範圍 |
|---|---|---|
| 0–4 | magnitude 0，\(m_0\) | 0…31 |
| 5 | sign 0，\(s_0\) | 0 或 1 |
| 6–10 | magnitude 1，\(m_1\) | 0…31 |
| 11 | sign 1，\(s_1\) | 0 或 1 |
| 12–15 | shared exponent code，\(E\) | 0…15 |

解碼值為

$$
z_0=(-1)^{s_0}m_0\,2^{E-7},\qquad
z_1=(-1)^{s_1}m_1\,2^{E-7}.
$$

Magnitude 採無隱含 leading bit 的整數 significand。所有 word patterns 都有有限的數值解釋。最小非零 magnitude 為 \(2^{-7}\)，最大為 \(31\cdot2^8=7936\)。量化器將零的 sign canonicalize 為 0，兩個零的 word 為 0。

Word 使用 `torch.int16` buffer 儲存相同的 16 個 bits。解碼前提升至 int32 並遮罩 `0xFFFF`。此格式在程式與 metrics 中標記為 `shared_e4_s1m5_pair`。

交換 lane 時保留 exponent，只交換兩組 6-bit sign/magnitude 欄位。

```text
swap = (word & 0xF000) | ((word & 0x003F) << 6) | ((word >> 6) & 0x003F)
```

Kernel 直接選取對應的 6-bit lane，省去實體交換 word 的額外 tensor。這與交換後讀取第一條 lane 的數值相同。

## 3. Scale、配對與量化

每個原始輸出 row \(c\) 使用一個 FP32 scale。對 clipping ratio \(a\in(0,1]\)，定義

$$
t_c=\begin{cases}
a\max_i|W_{ci}|/7936,&\max_i|W_{ci}|>0,\\
1,&\text{otherwise}.
\end{cases}
$$

程式在 scale 下溢成零時也使用正值 fallback。來源必須為有限數。先計算

$$
v_{ci}=\operatorname{clip}(W_{ci}/t_c,-7936,7936).
$$

將相鄰 intermediate channels 配成 \((v_0,v_1)\)，選擇

$$
e=\operatorname{clip}\left(
\left\lceil\log_2\left(\max\left(\frac{\max(|v_0|,|v_1|)}{31},2^{-7}\right)\right)\right\rceil,
-7,8\right),
$$

$$
m_l=\operatorname{clip}\left(\operatorname{round}_{\rm nearest\ even}(|v_l|/2^e),0,31\right),
\quad s_l=\mathbf1[v_l<0\land m_l\ne0],\quad E=e+7.
$$

最後將解碼值乘上該 lane 所屬輸出 row 的 \(t_c\)，捨入為 BF16。

| Projection | 配對方向 | Packed shape | Scale shape |
|---|---|---|---|
| Gate | 相鄰輸出 rows | `[ceil(F/2), D]` | `[F]` |
| Up | 相鄰輸出 rows | `[ceil(F/2), D]` | `[F]` |
| Down | 相鄰輸入 columns | `[D, ceil(F/2)]` | `[D]` |

Gate／Up 各 lane 使用自己的 row scale，共享 exponent 在 row-normalized 值上選擇。Down 的兩條 lane 共用該 Down row 的 scale。奇數 \(F\) 的最後一對補零，forward 以原始 width 裁切或 mask。

相近大小的 normalized 權重可共用 exponent 並保留較細的 magnitude 解析度。當兩者大小差距很大時，較小值可能捨入為零。這個取捨需以完整 FFN 校準與實測評估。

## 4. Forward 與完整 FFN

省略 batch 記號，保留 bias。原始 FFN 為

$$
a=Gx+b_G,\quad g=\operatorname{SiLU}(a),\quad
u=(U+L_U)x+b_U,\quad h=g\odot u,\quad
y=(D+L_D)h+b_D.
$$

\(L_U,L_D\) 表示 LoRA 更新。v9 將三個 backbone 換成解碼後的 \(\widehat G,\widehat U,\widehat D\)。

$$
\widehat g=\operatorname{SiLU}(\widehat Gx+b_G),\quad
\widehat u=(\widehat U+L_U)x+b_U,\quad
\widehat h=\widehat g\odot\widehat u,
$$

$$
\widehat y=(\widehat D+L_D)\widehat h+b_D.
$$

Gate 的量化發生在 SiLU 之前。Up 的 LoRA 在 Gate 相乘前加入。Down 的兩路 backbone 在 FP32 合併，加上一次 Down LoRA 和一次 bias，最後轉回 activation dtype。

令 \(S_0,S_1\) 分別選取偶數與奇數 intermediate channels，有

$$
S_0^TS_0+S_1^TS_1=I_F.
$$

兩路 Down 的合併為

$$
\widehat D S_0^T(S_0\widehat h)+\widehat D S_1^T(S_1\widehat h)
=\widehat D\widehat h.
$$

因此在理想實數算術下，lane 拆分精確保留量化後完整寬度 FFN 的輸出。Gate／Up 的兩路輸出按原 channel order interleave。近似誤差來自權重量化、clipping、浮點捨入，以及 recovery 對 adapter 的修改。

## 5. 誤差界

對單一配對，令步距 \(\Delta=2^e\)，忽略最後 BF16 捨入時，每個 lane 有

$$
|W_{ci}-t_c z_l|
\le |W_{ci}-t_c v_l|+\tfrac12t_c\Delta.
$$

第一項是 clipping 誤差，第二項是 magnitude rounding。實際 BF16 解碼再加上一項捨入誤差。這個界容許較小的 lane 捨入為零。

令 \(E_G=\widehat G-G\)、\(E_U=\widehat U-U\)、\(E_D=\widehat D-D\)，並固定兩側相同的 LoRA、bias 與輸入。定義 \(\Delta g=\widehat g-g\)、\(\Delta h=\widehat h-h\)，則

$$
\Delta h=\Delta g\odot u+\widehat g\odot(E_Ux),
$$

$$
\widehat y-y=(D+L_D)\Delta h+E_Dh+E_D\Delta h.
$$

SiLU 可採全域 Lipschitz 上界 \(L=1+\exp(-1)\)。因為其導數為 \(\sigma(a)+a\sigma(a)(1-\sigma(a))\)，且 \(|a|\sigma(a)(1-\sigma(a))\le|a|e^{-|a|}\le\exp(-1)\)。因此

$$
\|\Delta h\|_2
\le L\|E_Gx\|_2\|u\|_\infty+
\|\widehat g\|_\infty\|E_Ux\|_2,
$$

$$
\|\widehat y-y\|_2
\le(\|D+L_D\|_2+\|E_D\|_2)\|\Delta h\|_2+
\|E_D\|_2\|h\|_2.
$$

實際運算需另外計入 BF16／FP32 rounding。界控制絕對誤差，在參考輸出接近零時無法直接保證小的相對誤差。Recovery 改變 LoRA 後，對原始 baseline 的誤差還包含 adapter 更新項。

## 6. Gate／Up／Down 聯合校準

本節描述直接呼叫 `stripv9_runtime.run` 時的實驗流程，標準訓練入口會在 fit 評估後結束。

維持 fit、guide、search、official 的資料隔離。使用 guide split 收集完整 BF16 FFN 的輸入與輸出，每個 block 最多抽樣 2,048 個非 padding tokens。

Gate、Up、Down 各搜尋 `[1.0, 0.995, 0.99, 0.98, 0.95]`，總共 125 組。分別快取五組 Gate activation、五組含 LoRA 的 Up outputs，以及五組 packed Down candidates，在同一個 block 內重用。以完整 FFN normalized squared error 選擇

$$
\mathcal L_{\rm FFN}=
\frac{\sum_x\|\widehat F(x)-F_{\rm BF16}(x)\|_2^2}
{\sum_x\|F_{\rm BF16}(x)\|_2^2+\epsilon}.
$$

誤差相同時優先較大的 Gate clipping，再比較 Up、Down。有限誤差候選選定後才安裝 replacements。`--stripv9_no_joint_clipping` 固定三個 ratio 為 1。校準結束後釋放該 block 的候選與 activation cache。

## 7. Backward 與 recovery

本節為直接呼叫壓縮 runtime 的梯度處理規格。

Packed words、scales、Gate backbone 均為 frozen buffers。預設訓練原有 Up／Down LoRA A、B。`--stripv9_recovery_rank 4` 可固定原有 adapters，改為訓練額外的 Up／Down BF16 recovery branches，Gate 使用 frozen quantized projection。

令 \(\delta_y=\partial\mathcal L/\partial\widehat y\)。忽略 cast 的離散捨入，鏈式法則為

$$
\delta_h=(\widehat D+L_D)^T\delta_y,\quad
\delta_u=\widehat g\odot\delta_h,\quad
\delta_a=\operatorname{SiLU}'(\widehat Gx+b_G)\odot(\widehat u\odot\delta_h),
$$

$$
\delta_x=(\widehat U+L_U)^T\delta_u+\widehat G^T\delta_a.
$$

Gate 的輸入梯度仍需傳回前面 layers 的 adapters。Frozen Down backbone 的輸入梯度也必須傳回 Up LoRA。Reference 使用 PyTorch autograd，將解碼後 BF16 operands 提升至 FP32 執行兩路乘加。Triton 目前提供 inference forward，啟用梯度時自動使用 reference。

對 LoRA \(z=\lambda BAv\)，有

$$
\nabla_B\mathcal L=\lambda\delta_z(Av)^T,\quad
\nabla_A\mathcal L=\lambda B^T\delta_zv^T.
$$

固定量化 buffers 時，round、clipping、選 exponent 與 bit 操作無需梯度，也無需 STE。浮點 cast 的 backward 採 PyTorch 的混合精度梯度規則。

Recovery 預設 AdamW、lr `2e-5`、weight decay 0，最多 100 updates，每 25 updates 在 search split 選擇 adapter，候選包含 step 0。可選 reconstruction loss，係數預設 0。開啟時 teacher 使用原始 BF16 Gate、Up、Down，以及 recovery 前 adapter snapshots；teacher 輸出停止梯度。Teacher shadows 會額外占用記憶體。

## 8. 入口與輸出

Reasoning 預設 rank-32，generation launcher 沿用 rank-16。兩個標準入口均只執行 BF16 LoRA fit 與 official 評估，完成最後一個訓練 update 的評估後直接結束。訓練使用全部可用 training rows，取消 guide/search 保留切分。標準入口的 Gate／Up／Down 維持 BF16，後續的量化校準、替換、recovery 與 compression benchmark 均由直接呼叫壓縮 runtime 啟用。

```bash
GPU_ID=1 STRIP_SCORES_ONLY=1 bash cmd/stripv9_reasoning/run.sh
GPU_ID=1 TASKS=mbpp STRIP_SCORES_ONLY=1 bash cmd/stripv9_generation/run.sh
```

壓縮 runtime 的參數與 v8 對應，使用 `stripv9_` prefix。下列校準與 recovery 參數僅作用於直接呼叫壓縮 runtime，標準入口只使用 logging 的 scores-only 設定。

```text
--stripv9_backend auto|reference|triton
--stripv9_calibration_tokens 2048
--stripv9_no_joint_clipping
--stripv9_recovery_steps 100
--stripv9_recovery_rank 0
--stripv9_recovery_lr 2e-5
--stripv9_reconstruction_weight 0
--stripv9_scores_only
```

標準入口記錄 `phase=fit` 的訓練評估，scores-only 保留精簡輸出。直接呼叫壓縮 runtime 才會產生 `bf16_baseline`、`ffn_before_recovery`、`ffn_after_recovery`，記錄三個 clipping ratios 與格式名稱，並在完整輸出模式寫入 `predictions.json`、`stripv9_metrics.json`。

## 9. 儲存與驗證

令 \(P=\lceil F/2\rceil\)，三個 projection 的 packed payload 合計為 \(6DP\) bytes，FP32 scales 為 \(4(2F+D)\) bytes。原 BF16 payload 為 \(6DF\) bytes。偶數 \(F\) 時 weight payload 減半，另計 scales、bias、LoRA、recovery adapter 和其他模型層。

訓練 reference 會建立解碼權重與 autograd 暫存，其 peak memory 需實測。Lane 處理保留完整 FFN 算術，推論速度由解碼成本、tile utilization、backend 與 shapes 決定。

`tests/test_stripv9.py` 驗證以下行為。

- 全部 65,536 種 word patterns 的有限值解碼、lane swap 與 swap round-trip。
- 負值、零 row、奇數 width、clipping 與 rounding error bound。
- Reference／Triton projection 的數值與輸入梯度。
- 真實 Llama runtime 中 Gate／Up／Down 替換、continuation／額外 adapter recovery、BF16 Gate teacher。
- Attention 權重與模組 identity、planned／actual weight bytes、metrics 及 phase 順序。

```bash
PYTHONPATH=. /dataspace/P78123011/miniconda3/envs/py31014/bin/python tests/test_stripv9.py
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /dataspace/P78123011/miniconda3/envs/py31014/bin/python tests/test_stripv9.py
```

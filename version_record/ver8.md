# STRIPv8 — Packed FP8 Weights with Two-Lane BF16 FFN Computation

> Historical subversions: [v8.1–v8.6](revision_index.md#v8). This base document retains its original scope; related branches are recorded separately.

**Project** MediaTek_2026_LoRA

**狀態** `stripv8_packed.py`、`stripv8_triton.py` 和 `stripv8_runtime.py` 已實作本文件的 FP8 E4M3FN 儲存與兩路 BF16 計算。CPU、GPU1 A100 上的 byte round-trip、兩路輸出、LoRA / 輸入梯度與校準 / recovery smoke tests 已通過，完整任務評估待完成。以下數學推導描述理想實數運算，BF16 計算的捨入誤差另列。

## 1. 方法與精度

先以 BF16 在 Q、K、V、O、Up、Down 訓練標準 rank-32 LoRA，再對 FFN 的 Up／Down 做 FP8 量化與 LoRA recovery。Attention 保留完整 BF16 projections，作為 FFN 量化前後的共同輸入路徑。

FFN 保留完整 intermediate width，將 Up、Down 的 backbone 權重量化為帶 scale 的 FP8 E4M3FN。每個 16-bit word 儲存兩個 FP8 的原始 byte 編碼。Gate、RMSNorm、residual、task head、LoRA 與可選 recovery adapter 保持既有 BF16 權重精度。

精度配置如下。

| 項目 | 精度或操作 |
|---|---|
| Up / Down backbone 儲存 | FP8 E4M3FN，兩個編碼放入一個 int16 word |
| Scale | FP32，每個原始輸出 row 一個正 scale |
| 權重解碼 | FP8 數值乘 FP32 scale，轉成 BF16 |
| Up / Down 乘法 | BF16 operands，kernel 使用 FP32 accumulation |
| 兩路 Down 合併 | FP32 合併，最後轉 BF16 |
| LoRA / recovery | BF16 operands，累加策略由實作明確控制 |
| 校準誤差與 loss reduction | FP32 |

本文件把使用者所稱的「bf8」具體定義成 FP8 E4M3FN。此選擇需要配合 scale 校準。FP8 E4M3、E5M2 與 BF16 有不同的 sign、exponent、mantissa 配置。[NVIDIA FP8 格式說明](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-1.0.0/user-guide/examples/fp8_primer.html)

## 2. 打包、交換與解碼

令 backbone weight 為 \(W\in\mathbb R^{N\times K}\)。每個輸出 row \(c\) 以 clipping ratio \(a\) 決定 scale。E4M3FN 最大有限正值為 448，定義

$$
s_c=\begin{cases}
a\max_i|W_{ci}|/448,&\max_i|W_{ci}|>0,\\
1,&\text{otherwise},
\end{cases}
\qquad
Q_{ci}=\operatorname{round}_{\mathrm{E4M3FN}}
\left(\operatorname{clip}(W_{ci}/s_c,-448,448)\right).
$$

使用 round-to-nearest-even 的有限值轉換。先 clipping 再轉 FP8，避免 overflow 產生 NaN。來源權重和 scale 必須有限，scale 必須為正。\(Q\) 表示 FP8 數值，\(b=\operatorname{bits}_8(Q)\) 表示其 unsigned byte 編碼。兩者在程式中必須區分。

$$
\widehat W_{ci}=\operatorname{BF16}\left(s_c\operatorname{FP32}(Q_{ci})\right).
$$

沿 FFN intermediate channels 配對 \((2j,2j+1)\)。Up 打包對應的兩個 rows，Down 打包對應的兩個 columns，兩者使用相同的通道順序。

```text
word = b0 | (b1 << 8)
swap(word) = ((word & 0xFF) << 8) | ((word >> 8) & 0xFF)
first_byte(word) = word & 0xFF
lane0 = decode_E4M3FN(first_byte(word))
lane1 = decode_E4M3FN(first_byte(swap(word)))
```

以上位元操作在 unsigned 語意下進行。若用 int16 buffer，先提升至 int32 並 `& 0xFFFF`。`decode_E4M3FN` 要按 FP8 格式解碼，不能對 byte 做一般整數到浮點的數值轉型。交換讓同一套低 byte 解碼邏輯依序讀出兩條 lane，也可以直接 shift 取得高 byte。

16-bit word 在乘法前經過取值、FP8 解碼、scale 與 BF16 轉換。若將 `[b1 | b0]` 直接 bitcast 成 BF16，低 byte 的最高位會成為 BF16 exponent 的一部分，其餘位元成為 mantissa。交換後再算一次沒有本方法所需的線性分解關係，以下證明依賴明確的 lane 解碼。

奇數 intermediate width 在最後一對補一個 FP8 +0，Gate lane 也補零，計算後忽略 padding。令 hidden width 為 \(D\)、intermediate width 為 \(F\)、\(P=\lceil F/2\rceil\)。

| Buffer | Shape | Type |
|---|---|---|
| `up_words` | `[P, D]` | int16 位元容器 |
| `up_scale` | `[F]` | FP32 |
| `down_words` | `[D, P]` | int16 位元容器 |
| `down_scale` | `[D]` | FP32 |
| `original_width` | scalar | integer metadata |

Up 兩條 lane 各用原始 row 的 scale，Down 兩條 lane 共用該 Down row 的 scale。打包與交換對 FP8 bytes 是可逆操作。

## 3. 兩路計算為何保留完整 FFN

採 column-vector 記號。令原始 backbone 為 \(U,D\)，固定的 LoRA 更新為 \(L_U,L_D\)。令 \(b_U,b_D\) 為 bias，模型無 bias 時設為零。

$$
g(x)=\operatorname{SiLU}(Gx+b_G),\qquad
h=g(x)\odot[(U+L_U)x+b_U],\qquad
y=(D+L_D)h+b_D.
$$

量化解碼後的 backbone 為 \(\widehat U,\widehat D\)。令 \(S_0,S_1\) 分別選取偶數、奇數 intermediate channels，且

$$
S_0^TS_0+S_1^TS_1=I_F.
$$

定義每條 lane 的有效 Up rows、Down columns、Gate 與 bias。

$$
\widehat U_l=S_l\widehat U,\quad
\widehat D_l=\widehat D S_l^T,\quad
g_l=S_lg,\quad b_{U,l}=S_lb_U,\qquad l\in\{0,1\}.
$$

兩次讀取 packed words，各解碼對應 lane，執行

$$
\widehat h_l=g_l\odot[(\widehat U_l+S_lL_U)x+b_{U,l}],
\qquad
\widehat h=S_0^T\widehat h_0+S_1^T\widehat h_1,
$$

$$
\boxed{\widehat y=
\widehat D_0\widehat h_0+
\widehat D_1\widehat h_1+
L_D\widehat h+b_D.}
$$

因為逐元素乘法與通道選取相容，\(\widehat h_l=S_l\widehat h\)。因此

$$
\sum_{l=0}^1\widehat D_l\widehat h_l
=\widehat D\left(\sum_{l=0}^1S_l^TS_l\right)\widehat h
=\widehat D\widehat h.
$$

故兩路運算在實數算術下，精確等於完整寬度的量化 FFN。每個 intermediate channel 都用自己的 Gate、Up row 與匹配的 Down column，交換選取 lane 不會遺失任何通道。這個等式也說明，每路必須包含該路的 Up、Gate 乘法和 Down 貢獻，不能將兩個完整 FFN 的輸出任意平均。

Up LoRA 可先算完整 \(L_Ux\) 再分路。Down LoRA 接收重建的完整 \(\widehat h\)，加入一次。若要串流計算 Down LoRA，可分割其 A factor 的 columns，先加總 \(A_{D,0}\widehat h_0+A_{D,1}\widehat h_1\)，再乘 B。Down bias 也只加一次。

## 4. 對原 BF16 FFN 的近似誤差

以下比較使用相同輸入、Gate、LoRA、bias 與 Attention 設定。令

$$
E_U=\widehat U-U,\qquad E_D=\widehat D-D,
\qquad \Delta h=\operatorname{diag}(g)E_Ux.
$$

在忽略運算捨入、將解碼權重視為固定實數時，有

$$
\widehat h=h+\Delta h,
$$

$$
\boxed{\widehat y-y=(D+L_D)\operatorname{diag}(g)E_Ux
+E_Dh+E_D\operatorname{diag}(g)E_Ux.}
$$

以向量 2-norm 與其誘導矩陣 norm，可得

$$
\|\widehat y-y\|_2
\le
(\|D+L_D\|_2+\|E_D\|_2)
\|g\|_\infty\|E_U\|_2\|x\|_2
+\|E_D\|_2\|h\|_2.
$$

因此在輸入與 Gate 有界、解碼權重誤差足夠小時，輸出絕對誤差也受控制，且包含一個 Up、Down 誤差相乘的二階項。當 \(E_U=E_D=0\) 時，兩路計算還原完整 FFN 的實數輸出。

這是一個有條件的誤差界。FP8 clipping、下溢與輸出抵消可能使誤差增大，尤其 \(\|y\|\) 很小時，絕對誤差界無法保證小的相對誤差。BF16 乘法、各路累加及輸出轉型另外產生運算誤差 \(r_{\rm num}\)，實際輸出差需再加上此項。FP32 累加與兩路合併可降低累加捨入，量化版與原版不要求 bitwise 相同。

聯合校準 Up / Down 的 clipping ratios，以完整 FFN 的 held-out activations 最小化

$$
\mathcal L_{\rm FFN}=
\frac{\sum_x\|\widehat F(x)-F_{\rm BF16}(x)\|_2^2}
{\sum_x\|F_{\rm BF16}(x)\|_2^2+\epsilon}.
$$

量測值用來檢驗實際資料上的近似程度。理論界本身沒有預先給出任務準確率保證。上述誤差式假設兩側使用相同 LoRA。Recovery 改變 adapter 後，若仍和 recovery 前的 BF16 baseline 比較，需另外計入 adapter 更新造成的輸出差，並直接量測完整 FFN 誤差。

## 5. 梯度與 recovery

### 5.1 固定 FP8 backbone 時的反向傳播

校準後固定 packed words 與 scales。Recovery 預設只更新 Up / Down 原有 LoRA，也可固定原有 LoRA、額外訓練 BF16 recovery adapter。Gate、Attention、其他權重保持 frozen。

令 \(\delta_y=\partial\mathcal L/\partial\widehat y\)，並定義

$$
T=\widehat D+L_D,\quad
V=\widehat U+L_U,\quad
u=Vx+b_U,\quad \widehat h=g\odot u.
$$

完整反向公式為

$$
\delta_h=T^T\delta_y,\qquad
\delta_u=g\odot\delta_h,\qquad
\delta_g=u\odot\delta_h,
$$

$$
\boxed{\delta_x=V^T\delta_u+
G^T[\operatorname{SiLU}'(Gx+b_G)\odot\delta_g].}
$$

Gate 權重 frozen 時，仍需讓 Gate 分支對輸入的梯度通過。每條 lane 使用相同的 backward 規則，並將來自兩條 lane 的輸入梯度相加。

特別是 Down backbone 必須提供

$$
\delta_{h,\rm backbone}=\widehat D^T\delta_y.
$$

即使 \(\widehat D\) 沒有可訓練參數，這條梯度仍決定 Up LoRA 的更新。只對 Down adapter 反傳會漏掉 backbone 對 Up 的梯度。

### 5.2 LoRA factor 的梯度

對任一 projection 的 adapter \(z=\lambda BA v\)，令 \(\delta_z\) 為其輸出梯度，則對單一輸入有

$$
\nabla_B\mathcal L=\lambda\delta_z(Av)^T,\qquad
\nabla_A\mathcal L=\lambda B^T\delta_zv^T,\qquad
\delta_{v,\rm adapter}=\lambda A^TB^T\delta_z.
$$

Batch / tokens 上對上述 outer products 加總。Up 使用 \(v=x,\delta_z=\delta_u\)，Down 使用 \(v=\widehat h,\delta_z=\delta_y\)。額外 recovery adapter 使用相同公式，並與既有分支的輸入梯度相加。所有分支的 bias、scaling 與加總位置應和 forward 一致。

### 5.3 Autograd 實作要求

- Packed bytes 和 scales 設為 buffers，固定量化 backbone 無需對 round、clip、byte swap 求導，也無需 STE。
- Differentiable reference 將固定 bytes 解碼為 BF16 權重後，以 `F.linear` 和標準張量操作計算兩路。Reference 將已捨入為 BF16 的 operands 提升到 FP32 執行乘加，以保留 Down 各路的 FP32 結果供合併，部署 Triton kernel 則直接使用 BF16 dot 與 FP32 accumulator。解碼可在 `no_grad` 下完成，使用該權重的 linear 與輸入路徑需在 autograd graph 中。
- 自訂 kernel 若只有 inference forward，recovery 時切換到 differentiable reference。若提供 `autograd.Function`，backward 用 forward 相同的解碼 BF16 權重實作轉置乘法，並保留 Gate、LoRA、兩路加總的鏈式法則。Backward 不可改用原始未量化權重。
- `requires_grad_(False)` 僅凍結權重。將整個 packed projection 包在 `no_grad` 或對其 activation `detach`，會切斷需要的輸入梯度。
- BF16 cast 的梯度由 PyTorch 依浮點 cast 規則傳遞。這是混合精度訓練採用的梯度近似，包含捨入的離散 forward 在實數意義下沒有同一個光滑導數。Loss、誤差 reduction 與可控的累加使用 FP32。
- 自訂 backward 若在兩路累加輸入梯度，使用無資料競爭的 reduction。兩路共同使用的輸入與 LoRA 參數，其梯度必須加總。

若未來要訓練量化 backbone，需另外保留可訓練 master weights，明確定義 fake quantization、clipping 與 STE 或其他 surrogate gradient。那會改變本節固定 backbone 的訓練設定。

## 6. 校準、訓練與評估流程

以下壓縮與 recovery 流程適用於 reasoning。NLG（Natural Questions、GSM8K、MBPP）採 rank-16 BF16 LoRA，使用去重並排除 evaluation overlap 後的全部 training rows，不再預留 pruning guide/search，訓練期間及最後一次更新後評估 official split，之後直接結束。NLG 不執行後續 Attention pruning、FFN FP8 replacement、recovery 或 compression benchmark。

保留現有 fit、guide、search、official 的資料隔離、seed、batch sizes 與 decoding 設定。

1. 在 fit split 以 BF16 訓練 rank-32 LoRA，保存 intact BF16 baseline 的 official score。
2. Attention 維持原始完整 BF16 projection，以完整 BF16 FFN 輸出作為校準基準。
3. 用 guide split 收集每個 block 在 input RMSNorm 之後、residual addition 之前的完整 FFN 輸入輸出，排除 padding。每個 block 以相同 seed 均勻抽樣最多 2,048 tokens。
4. 對 Up、Down 各搜尋 clipping grid `[1.0, 0.995, 0.99, 0.98, 0.95]`。使用和最終部署相同的 FP8 解碼、BF16 operand、Gate 與 LoRA 計算。以 FP32 計算完整 FFN reconstruction error，誤差相同時優先較大的 Up ratio，再優先較大的 Down ratio。
5. 僅打包最佳候選，逐 block 釋放校準記憶體。使用完整 Attention 與 FP8 FFN，評估 `ffn_before_recovery`。
6. 固定量化 backbone 與 scales，預設 continuation recovery 更新 Up / Down 既有 LoRA。使用 AdamW、learning rate `2e-5`、weight decay 0，最多 100 updates，每 25 updates 評估 search split，保留含 step 0 在內的最佳候選，平手選較早 update。
7. 可選額外 BF16 rank-4 recovery adapter，A 以小 Gaussian 初始化，B 初始化為零。可選 FFN reconstruction loss，係數預設 0。Teacher 使用目前 student 的 FFN 輸入，teacher output 停止梯度。
8. 恢復 search-selected adapter 後評估 official split。部署量測前釋放 teacher、原始 backbone shadows 和校準 tensors。

## 7. Kernel、記憶體與驗證

Kernel 按 tile 讀取 packed words，選出第一條 lane，解碼並以 BF16 做 Up，再乘該 lane 的 Gate。交換 bytes 後以相同邏輯計算第二條 lane。各路 Down 使用匹配的 column lane，以 FP32 累加兩路貢獻。實際排程可融合或分開，但需維持上述數學關係。

兩路涵蓋完整 intermediate width，因此 backbone 乘加量與完整寬度計算同階。交換、解碼、kernel launch 與額外的 activation 搬移會影響時間，壓縮比例不直接推導出速度提升。

Up / Down packed payload 合計為 \(4DP\) bytes，scale payload 為 \(4(F+D)\) bytes。相較原始 BF16 Up / Down 的 \(4DF\) bytes，偶數 F 時 packed payload 減半。另計 LoRA、bias、padding、其他層和任何 BF16 shadows。量測 deployed bytes、peak allocated memory、median / p95 latency，區分 reference 與 packed kernel。

驗證必須包含以下項目。

- 所有有限 FP8 byte patterns 的 pack、swap、decode round-trip，負值、正負零、subnormal、零 row、奇數 F 與 padding。NaN 編碼應被輸入驗證拒絕。
- 在相同解碼權重下，比較完整寬度 reference 與兩路 reference。另以 FP32 算術檢查分解等式，再量測 BF16 與 kernel 的數值差。
- 比較 FP8 FFN 與原 BF16 FFN，報告每個 block 與整體 reconstruction error，並使用相同 Attention 設定 隔離量化影響。
- 以非零 LoRA 與 bias 檢查 Up 在 Gate 前加入、Down adapter 和 bias 各加入一次。
- 固定解碼權重，以光滑 FP32 reference 驗證解析梯度。BF16 reference 與自訂 backward 比較 activation 和 LoRA gradients，數值容許差需考量 BF16 捨入，避免對 BF16 cast 直接用極小有限差分。
- 檢查 Down backbone 對 Up LoRA 的梯度存在，兩路輸入梯度相加，packed bytes 與 scales 在 recovery 後不變。
- 報告 `bf16_baseline`、`ffn_before_recovery`、`ffn_after_recovery` 的完整 official scores，以及 recovery mode、rank、selected step、FP8 格式、clipping、bytes 和 latency。

## 8. 實作位置

| 檔案 | 實作內容 |
|---|---|
| `stripv8_packed.py` | INT8 quantizer 改為 scaled E4M3FN，依原始 FP8 bytes 打包，加入兩路 BF16 reference，保留正確 LoRA 和 bias 位置 |
| `stripv8_triton.py` | 將 INT8 解碼改為 E4M3FN 解碼，實作對應 lane 計算與 FP32 合併，明確控制 output cast |
| `stripv8_runtime.py` | 校準改用 FP8 兩路 reference，recovery 保留輸入梯度，precision metadata 改為 FP8 E4M3FN，保留 BF16 baseline |
| `stripv8_generation.py` | 共用 BF16 LoRA 訓練與評估，設定 `post_fit_pruning=False`，評估後直接結束 |

既有 `--torch_dtype bfloat16` 表示模型的浮點權重與 activation 設定。部署時 packed backbone 的 FP8 儲存格式由 STRIPv8 replacement 決定。舊 run 的既有結果屬於 INT8 版本。新版沿用既有輸出檔案種類與 scores-only 設定，以新的 version 名稱區分實驗。

### MBPP 輸入修正

MBPP prompt 包含題目、資料集提供的公開 `test_list` 與必要的 `test_setup_code`，以 `Python code:\n` 作為 response 邊界。Target 程式碼統一為 LF 換行。原先將題目和程式直接串接，會使 base model 延續題目文字。評估仍沿用既有 Python AST exact match，新舊 prompt 的結果需以各自 run 名稱區分。

### Overhead 資料對應

`logs/stripv8/overhead/v8_*` 對應本版 v8 的完整 Attention + FP8 Up/Down 執行路徑，原始量測名稱為 `mlp_fp8_*`，更正名稱時保留量測值。FP8 Gate/Up/Down 為另一個量化範圍的對照。先前誤加的 Attention factorization 50%／95% 實驗已移至 `overhead/legacy_attention_factorization`，排除於本版 v8 主比較。

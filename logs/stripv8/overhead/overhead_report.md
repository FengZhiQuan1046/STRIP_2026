# STRIPv8 GPU1 inference 與 training overhead 報告


## 量測結果與適用範圍


僅量化 Up／Down 相對於匹配相同 adapter 計算方式的 BF16，在 B=1、S=128 的 forward latency 為 94.760 ms，相對 33.750 ms 為 2.81 倍。推論峰值為 11.658 GiB，相對 15.155 GiB 減少 23.08%。同樣 scope 的 recovery step 為 392.648 ms，相對 BF16 的 90.595 ms 為 4.33 倍，峰值則由 18.572 GiB 變成 28.971 GiB。


本版 v8 定義為完整 Attention、FP8 Up/Down 兩路 BF16 forward 與 Up/Down LoRA recovery。原先誤標的 Attention factorization 50%／95% 實驗已移至 `legacy_attention_factorization`。目前 `v8_*` 數據原本以 `mlp_fp8_*` 名稱實測，改名後保留原始量測數值。這條執行路徑與修正後 v8 的 FFN kernels、adapter 與 recovery 計算相同。


本次模型使用相同 pretrained Llama-3-8B、固定 seed、synthetic token shapes 與 clipping=1，在實體 GPU1 依序以獨立程序量測。既有 scores-only run 未保存 trained adapter checkpoint，因此此處衡量相同架構與計算路徑的 overhead。主比較涵蓋 v8、全 MLP FP8 對照、原始 BF16 及兩種 BF16 LoRA 對照。


## 硬體、軟體與量測設定


| 項目 | 設定 |
| --- | --- |
| 量測起始時間（Asia/Taipei） | 2026-12-02 15:58:56 +0800 |
| GPU | NVIDIA A100 80GB PCIe |
| GPU index | 實體 GPU1，程序內 CUDA device 0 |
| 模型 | meta-llama/Meta-Llama-3-8B |
| Torch | 2.7.0+cu118 |
| CUDA runtime | 11.8 |
| Transformers | 4.56.1 |
| Triton | 3.3.0 |
| dtype / Attention | BF16 / SDPA，GQA 32 Q heads、8 KV heads |
| 模型尺寸 | 32 layers，hidden 4096，intermediate 14336，vocab 128256 |
| LoRA | rank 32，alpha 64，Q/K/V/O/Up/Down；warmup updates 後計時 |
| 矩陣乘法 | FP32 reference 停用 TF32；Triton 使用 BF16 dot、FP32 accumulation |
| prefill shapes | B×S = 1×128、1×512、4×128、1×2048；輸出所有位置 logits |
| 推論樣本 | 3 次 warmup，12 次正式量測，CUDA events 加同步 wall clock |
| decode | B=1，初始 context 128／512；每輪 32 tokens，略過前 4，重複 2 輪 |
| training | 2 次 warmup，5 次正式 steps；microbatch 單步，無 gradient accumulation／checkpointing |
| optimizer | AdamW lr 2e-5，weight decay 0；state dtype 沿用實際 BF16 參數，無 FP32 master copy |
| full backward / full AdamW | 另測全 BF16 參數反傳，以及含 default AdamW 的完整 step，與 LoRA scope 分開解讀 |
| 記憶體 | GiB = 2^30 bytes；torch.cuda.memory_allocated/max_memory_allocated |
| 控制項 | 單程序、單 GPU、無 torch.compile／CUDA graphs／adapter merge；沒有鎖定 GPU clocks |


`environment.json` 包含 driver、GPU properties 與執行快照，`source_sha256.json` 記錄量測程式與 v8 關鍵來源檔 hash。其他 GPU 仍有任務，CPU／記憶體頻寬及功耗環境可能有變動。所有 median、p95、raw samples 均保留供重查。


## 比較設定


| variant | 權重／計算方式 | 用途 |
| --- | --- | --- |
| bf16_plain | 原始 BF16 LLM，無 adapter | 原始模型推論與 full-backward 參考 |
| bf16_lora | repo 原始 LoRA forward | 保留目前訓練入口的真實行為 |
| bf16_matched_adapter | BF16 Up/Down，使用 v8 相同 B(Ax) update | 隔離 FP8 儲存與解碼成本的配對基準 |
| v8 | Up/Down FP8、Gate BF16、Attention 完整、低秩 adapter | 目前 v8 的 inference／recovery 執行路徑 |
| mlp_fp8_all | Gate/Up/Down 全部 FP8，Attention 完整 | 補充常見的全 MLP quantization 範圍 |


### LoRA 實作造成的額外成本


本 repo 的 `models/lora_layer.py` 先做 `B @ A`，建立完整 dense ΔW，再用 `F.linear(x, ΔW)`。這會在每次 forward 計算與配置完整 ΔW。v8 的 `PackedLoRA` 對 Up／Down 使用 `B(Ax)`。因此 BF16 repo LoRA 與 FP8 模型的差異同時包含 adapter 的計算方式改變。新增的 matched adapter baseline 保留 Attention 的 repo LoRA，只把 BF16 Up／Down 換成與 v8 相同的低秩 update，以便量化比較。


實作位置包括 [repo LoRA](/workspace/P78123011/MediaTek_2026_LoRA/models/lora_layer.py:737)、[PackedLoRA](/workspace/P78123011/MediaTek_2026_LoRA/stripv8_packed.py:88) 與 [FP8 kernel](/workspace/P78123011/MediaTek_2026_LoRA/stripv8_triton.py:16)。


## 整體 inference


以下為無 hooks、無 FLOPs counter 的正式量測，包含所有 Transformer layers 與 LM head。Prefill 使用 `use_cache=False`。


| 設定 | B | S | GPU median ms | GPU p95 ms | wall median ms | tokens/s | weight GiB | peak GiB | 額外 peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 原始 BF16 | 1 | 128 | 21.655 | 22.681 | 21.680 | 5904.0 | 14.958 | 14.998 | 0.032 |
| 原始 BF16 | 1 | 512 | 52.077 | 55.018 | 52.103 | 9826.8 | 14.958 | 15.092 | 0.127 |
| 原始 BF16 | 4 | 128 | 51.489 | 51.951 | 51.515 | 9938.9 | 14.958 | 15.092 | 0.127 |
| 原始 BF16 | 1 | 2048 | 183.616 | 185.175 | 183.650 | 11151.7 | 14.958 | 15.471 | 0.506 |
| BF16 repo LoRA | 1 | 128 | 54.753 | 60.518 | 54.778 | 2336.7 | 15.079 | 15.317 | 0.231 |
| BF16 repo LoRA | 1 | 512 | 98.709 | 103.780 | 98.735 | 5185.6 | 15.079 | 15.349 | 0.262 |
| BF16 repo LoRA | 4 | 128 | 98.283 | 104.991 | 98.341 | 5206.4 | 15.079 | 15.348 | 0.262 |
| BF16 repo LoRA | 1 | 2048 | 294.060 | 302.343 | 294.096 | 6963.7 | 15.079 | 15.592 | 0.506 |
| BF16 matched adapter | 1 | 128 | 33.750 | 40.592 | 33.773 | 3790.0 | 15.079 | 15.155 | 0.069 |
| BF16 matched adapter | 1 | 512 | 69.566 | 71.370 | 69.593 | 7357.1 | 15.079 | 15.214 | 0.127 |
| BF16 matched adapter | 4 | 128 | 68.868 | 70.870 | 68.895 | 7431.6 | 15.079 | 15.214 | 0.127 |
| BF16 matched adapter | 1 | 2048 | 228.434 | 230.079 | 228.470 | 8964.0 | 15.079 | 15.592 | 0.506 |
| v8（完整 Attention＋FP8 Up/Down） | 1 | 128 | 94.760 | 96.487 | 94.789 | 1350.4 | 11.581 | 11.658 | 0.069 |
| v8（完整 Attention＋FP8 Up/Down） | 1 | 512 | 299.511 | 303.288 | 299.577 | 1709.1 | 11.581 | 11.716 | 0.127 |
| v8（完整 Attention＋FP8 Up/Down） | 4 | 128 | 299.399 | 303.252 | 299.429 | 1709.9 | 11.581 | 11.716 | 0.127 |
| v8（完整 Attention＋FP8 Up/Down） | 1 | 2048 | 1173.121 | 1174.093 | 1173.166 | 1745.7 | 11.581 | 12.095 | 0.506 |
| FP8 Gate/Up/Down | 1 | 128 | 120.421 | 122.100 | 120.454 | 1062.6 | 9.833 | 9.909 | 0.069 |
| FP8 Gate/Up/Down | 1 | 512 | 404.980 | 408.644 | 405.137 | 1263.8 | 9.833 | 9.967 | 0.127 |
| FP8 Gate/Up/Down | 4 | 128 | 405.709 | 409.375 | 405.758 | 1261.8 | 9.833 | 9.967 | 0.127 |
| FP8 Gate/Up/Down | 1 | 2048 | 1597.913 | 1600.885 | 1598.044 | 1281.6 | 9.833 | 10.346 | 0.506 |


![Inference comparison](inference_comparison.png)


### 相對 overhead


| 設定 | S | latency / 原始 BF16 | latency / matched BF16 | latency / 全 MLP FP8 | peak 相對原始 BF16 減少 % |
| --- | --- | --- | --- | --- | --- |
| 原始 BF16 | 128 | 1.000× | 0.642× | 0.180× | 0.00 |
| 原始 BF16 | 512 | 1.000× | 0.749× | 0.129× | 0.00 |
| BF16 repo LoRA | 128 | 2.528× | 1.622× | 0.455× | -2.13 |
| BF16 repo LoRA | 512 | 1.895× | 1.419× | 0.244× | -1.70 |
| BF16 matched adapter | 128 | 1.559× | 1.000× | 0.280× | -1.05 |
| BF16 matched adapter | 512 | 1.336× | 1.000× | 0.172× | -0.80 |
| v8（完整 Attention＋FP8 Up/Down） | 128 | 4.376× | 2.808× | 0.787× | 22.27 |
| v8（完整 Attention＋FP8 Up/Down） | 512 | 5.751× | 4.305× | 0.740× | 22.37 |
| FP8 Gate/Up/Down | 128 | 5.561× | 3.568× | 1.000× | 33.93 |
| FP8 Gate/Up/Down | 512 | 7.777× | 5.821× | 1.000× | 33.96 |


### KV-cache decode


Decode 的 context 會隨輸出的 32 tokens 增長。下列是排除每輪前 4 tokens 的 56 個樣本，peak 包含 model weights、KV cache 及該輪臨時 tensors。


| 設定 | 初始 context | median ms/token | p95 ms/token | tokens/s | peak GiB |
| --- | --- | --- | --- | --- | --- |
| 原始 BF16 | 128 | 20.164 | 20.271 | 49.59 | 14.985 |
| 原始 BF16 | 512 | 19.977 | 20.099 | 50.06 | 15.053 |
| BF16 repo LoRA | 128 | 47.351 | 47.408 | 21.12 | 15.325 |
| BF16 repo LoRA | 512 | 47.491 | 47.579 | 21.06 | 15.391 |
| BF16 matched adapter | 128 | 32.941 | 33.399 | 30.36 | 15.169 |
| BF16 matched adapter | 512 | 33.001 | 33.397 | 30.30 | 15.235 |
| v8（完整 Attention＋FP8 Up/Down） | 128 | 37.706 | 37.914 | 26.52 | 11.671 |
| v8（完整 Attention＋FP8 Up/Down） | 512 | 37.839 | 38.148 | 26.43 | 11.737 |
| FP8 Gate/Up/Down | 128 | 39.899 | 40.162 | 25.06 | 9.923 |
| FP8 Gate/Up/Down | 512 | 40.036 | 40.411 | 24.98 | 9.989 |


## 整體 training


`lora_all` 更新 Q/K/V/O/Up/Down 的 LoRA，對應初始 fit。`recovery` 僅更新 Up/Down LoRA，對應目前 v8 預設 recovery scope。所有 scope 均使用 task-style causal LM loss，包含 LM head 與 cross-entropy。每個 variant 的正式 training 量測獨立於 instrumentation。分項 median 相加可能與 total median 略有不同。


| 設定 | scope | B | S | forward ms | backward ms | AdamW ms | 總 GPU ms | wall ms | peak GiB | optimizer GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 原始 BF16 | full_backward | 1 | 128 | 24.535 | 47.468 | 0.003 | 71.839 | 71.867 | 29.968 | 0.000 |
| 原始 BF16 | full_backward | 1 | 512 | 53.653 | 103.084 | 0.003 | 156.530 | 156.560 | 30.058 | 0.000 |
| 原始 BF16 | full_backward | 4 | 128 | 53.765 | 101.720 | 0.003 | 155.210 | 155.240 | 30.058 | 0.000 |
| 原始 BF16 | full_adamw | 1 | 128 | 24.951 | 46.832 | 201.883 | 273.587 | 273.621 | 74.836 | 29.915 |
| 原始 BF16 | full_adamw | 1 | 512 | 51.005 | 103.377 | 202.253 | 356.427 | 356.463 | 74.927 | 29.915 |
| 原始 BF16 | full_adamw | 4 | 128 | 50.528 | 102.527 | 202.248 | 355.203 | 355.241 | 74.927 | 29.915 |
| BF16 repo LoRA | lora_all | 1 | 128 | 56.070 | 78.099 | 1.937 | 136.041 | 136.069 | 25.749 | 0.242 |
| BF16 repo LoRA | lora_all | 1 | 512 | 104.922 | 146.321 | 1.991 | 252.774 | 252.803 | 28.462 | 0.242 |
| BF16 repo LoRA | lora_all | 4 | 128 | 103.969 | 144.353 | 1.985 | 250.239 | 250.311 | 28.462 | 0.242 |
| BF16 repo LoRA | recovery | 1 | 128 | 56.405 | 64.514 | 1.012 | 121.932 | 121.963 | 25.858 | 0.141 |
| BF16 repo LoRA | recovery | 1 | 512 | 105.859 | 127.712 | 1.025 | 234.347 | 234.378 | 28.453 | 0.141 |
| BF16 repo LoRA | recovery | 4 | 128 | 105.348 | 127.060 | 1.017 | 233.877 | 233.904 | 28.453 | 0.141 |
| BF16 matched adapter | recovery | 1 | 128 | 40.365 | 47.986 | 2.250 | 90.595 | 90.623 | 18.572 | 0.141 |
| BF16 matched adapter | recovery | 1 | 512 | 70.534 | 72.465 | 1.012 | 143.805 | 143.835 | 21.161 | 0.141 |
| BF16 matched adapter | recovery | 4 | 128 | 69.896 | 71.332 | 1.023 | 142.583 | 142.614 | 21.161 | 0.141 |
| v8（完整 Attention＋FP8 Up/Down） | recovery | 1 | 128 | 307.429 | 84.231 | 1.012 | 392.648 | 392.677 | 28.971 | 0.141 |
| v8（完整 Attention＋FP8 Up/Down） | recovery | 1 | 512 | 525.604 | 281.052 | 1.011 | 807.669 | 807.706 | 31.443 | 0.141 |
| v8（完整 Attention＋FP8 Up/Down） | recovery | 4 | 128 | 527.675 | 281.394 | 1.004 | 810.207 | 810.239 | 31.443 | 0.141 |
| FP8 Gate/Up/Down | recovery | 1 | 128 | 459.909 | 111.320 | 1.009 | 572.050 | 572.104 | 34.001 | 0.141 |
| FP8 Gate/Up/Down | recovery | 1 | 512 | 775.277 | 384.960 | 1.012 | 1159.846 | 1159.928 | 36.478 | 0.141 |
| FP8 Gate/Up/Down | recovery | 4 | 128 | 773.851 | 383.032 | 1.009 | 1157.887 | 1157.967 | 36.478 | 0.141 |


![Training comparison](training_comparison.png)


`bf16_plain/full_backward` 僅反傳，`bf16_plain/full_adamw` 加上完整 AdamW step。後者實際建立全模型的 BF16 optimizer states，峰值包含 optimizer 暫存。這兩個 scope 更新約 80 億參數，對量化與 recovery 的配對結論，使用相同 Up/Down LoRA scope 的 BF16 matched adapter。


### Training 的 saved tensors 與梯度


| 設定 | scope | 可訓練參數量 | gradient GiB | saved 非持久 tensors GiB |
| --- | --- | --- | --- | --- |
| 原始 BF16 | full_backward | 8,030,261,248 | 14.958 | 0.831 |
| BF16 repo LoRA | lora_all | 65,011,712 | 0.121 | 10.218 |
| BF16 repo LoRA | recovery | 37,748,736 | 0.070 | 10.035 |
| BF16 matched adapter | recovery | 37,748,736 | 0.070 | 3.145 |
| v8（完整 Attention＋FP8 Up/Down） | recovery | 37,748,736 | 0.070 | 16.926 |
| FP8 Gate/Up/Down | recovery | 37,748,736 | 0.070 | 23.707 |


Saved 數據是 autograd 保存過的非持久 storage 去重總量，包含 activations、解碼權重與 dense ΔW 等暫存。它累積整個 forward 中保存過的 storage，沒有做 live-range peak 分析，不能與 weight、gradient、optimizer 相加當成訓練峰值。


Recovery 使用 differentiable reference，會將 FP8 權重解碼、捨入成 BF16，再提升成 FP32 做兩路乘加。需要輸入梯度的層會為 backward 保存這些浮點 tensors，因此 inference 的權重儲存優勢不會直接等比例轉成 recovery peak 優勢。FP32 reference 停用 TF32，SGEMM 路徑與 BF16 Tensor Core 路徑的 latency 也不同。


## FLOPs 定義與整體數據


以一次乘法加一次加法為 2 FLOPs，使用 PyTorch dispatch 計算 GEMM／BMM／SDPA。補上 GQA 的 Q/KV-head 維度支援，並對 dispatch 無法看到的 Triton packed matmul 加回解析值。這裡的 FLOPs 是邏輯 matmul＋attention 運算量，沒有計入所有轉型、量化、位元操作、padding 和逐元素操作。Norm 的逐元素估值另列。數據單位 T FLOPs 表示 10^12 次運算。


Fused causal SDPA 採 dense-equivalent FLOPs，按完整 S×S 計數。實際 kernel 可能跳過 causal 上三角，因此這個數值與硬體真正執行的指令數不同。報告提供 logical FLOPs 與 latency，兩者不能互相替代。


| 設定 | scope | S | forward T FLOPs | backward T FLOPs | 合計 T FLOPs |
| --- | --- | --- | --- | --- | --- |
| 原始 BF16 | inference | 128 | 1.929783 | 0.000000 | 1.929783 |
| 原始 BF16 | inference | 512 | 7.822209 | 0.000000 | 7.822209 |
| 原始 BF16 | full_backward | 128 | 1.929783 | 3.863860 | 5.793642 |
| BF16 repo LoRA | inference | 128 | 3.561870 | 0.000000 | 3.561870 |
| BF16 repo LoRA | inference | 512 | 13.371307 | 0.000000 | 13.371307 |
| BF16 repo LoRA | lora_all | 128 | 3.561870 | 5.193958 | 8.755828 |
| BF16 repo LoRA | recovery | 128 | 3.561870 | 4.624203 | 8.186073 |
| BF16 matched adapter | inference | 128 | 2.368943 | 0.000000 | 2.368943 |
| BF16 matched adapter | inference | 512 | 9.321153 | 0.000000 | 9.321153 |
| BF16 matched adapter | recovery | 128 | 2.368943 | 2.253348 | 4.622291 |
| v8（完整 Attention＋FP8 Up/Down） | inference | 128 | 2.368943 | 0.000000 | 2.368943 |
| v8（完整 Attention＋FP8 Up/Down） | inference | 512 | 9.321153 | 0.000000 | 9.321153 |
| v8（完整 Attention＋FP8 Up/Down） | recovery | 128 | 2.368943 | 2.253348 | 4.622291 |
| FP8 Gate/Up/Down | inference | 128 | 2.368943 | 0.000000 | 2.368943 |
| FP8 Gate/Up/Down | inference | 512 | 9.321153 | 0.000000 | 9.321153 |
| FP8 Gate/Up/Down | recovery | 128 | 2.368943 | 2.253348 | 4.622291 |


### 解析關係


令 T=B×S、hidden width D、intermediate width F，Attention 的 KV width 為 K。

- Dense projection 的 matmul FLOPs 為 $2T N_{in}N_{out}$。
- Gate／Up／Down backbone 總計為 $6TDF$。FP8 儲存維持完整寬度，邏輯 matmul FLOPs 相同。
- 低秩 LoRA update `B(Ax)` 為 $2Tr(N_{in}+N_{out})$。
- Repo materialized update `linear(x, B@A)` 為 $2rN_{in}N_{out}+2TN_{in}N_{out}$，另有 scale／加總。
- Dense-equivalent SDPA forward 為 $4BH_qS_qS_kd$。Fused backward 計數包含一次 QK 重算與 dP/dV/dQ/dK 的四次乘法。
- RMSNorm 估計為每 row $4D+2$ FLOPs，將 rsqrt 視為一次操作。不同硬體指令實作會有差異。

v8 保留原始 Attention projections，量化影響集中在 Up/Down backbone、解碼與 adapter 計算。


### Packed kernel 的 tile padding 與解碼工作量


Triton 使用 BM=16、BN=32、BK=32。模型的 projection widths 均能整除對應 tile，prefill 的 M=128／512／2048 沒有 M padding。單 token decode 的 M=1 仍執行 M=16 的 tensor-core tile，packed projection 的 padded matmul 工作量因此為 logical matmul 的 16 倍。這個倍率只作用於 packed projection，整個模型還有 Attention、Gate、adapter 和 LM head。


| 設定 | 工作負載 | logical forward G FLOPs | packed logical G FLOPs | packed padded G FLOPs | 解碼 lanes ×10⁹ |
| --- | --- | --- | --- | --- | --- |
| 原始 BF16 | prefill | 1929.783 | 0.000 | 0.000 | 0.000 |
| 原始 BF16 | decode_after_128 | 15.077 | 0.000 | 0.000 | 0.000 |
| BF16 repo LoRA | prefill | 3561.870 | 0.000 | 0.000 | 0.000 |
| BF16 repo LoRA | decode_after_128 | 351.695 | 0.000 | 0.000 | 0.000 |
| BF16 matched adapter | prefill | 2368.943 | 0.000 | 0.000 | 0.000 |
| BF16 matched adapter | decode_after_128 | 103.736 | 0.000 | 0.000 | 0.000 |
| v8（完整 Attention＋FP8 Up/Down） | prefill | 2368.943 | 962.073 | 962.073 | 30.065 |
| v8（完整 Attention＋FP8 Up/Down） | decode_after_128 | 103.736 | 7.516 | 120.259 | 3.758 |
| FP8 Gate/Up/Down | prefill | 2368.943 | 1443.109 | 1443.109 | 45.097 |
| FP8 Gate/Up/Down | decode_after_128 | 103.736 | 11.274 | 180.389 | 5.637 |


每個 M tile 都會解碼對應的權重 tile，所以 decode／scale 工作隨 ceil(M/16) 重複。Lane evaluations 與 padded matmul 是根據目前 kernel tile 的解析估計，未把 bit operations 或 exp2 精確換算成硬體 FLOPs，也未將 weight load requests 視為 DRAM traffic。詳細推導值見 `analytical_workloads.csv`。



## Attention／MLP／Norm 分組


以下以 B=1、S=128 inference 比較。每個 group 只加總互不包含的頂層 Attention、MLP、Norm；Embedding 和 LM head 分開列出。Global FLOPs 還包括獨立 RoPE module 的 frequency outer product，S=128 為 16,384 FLOPs、S=512 為 65,536 FLOPs，該項另見逐模組 CSV。`isolated sum` 是各模組獨立呼叫的 median 加總，包含小型呼叫的 launch／同步環境，與完整 forward pipeline 的時間不同。`kernel busy` 是 profiler 內屬於該 group 的 GPU kernel duration 加總，排除 CPU enqueue 間隙。


| 設定 | group | 數量 | weights GiB | forward T FLOPs | isolated sum ms | kernel busy ms | 最大單模組額外 peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 原始 BF16 | Attention | 32 | 2.5000 | 0.352187 | 10.431 | 7.084 | 4.50 |
| 原始 BF16 | MLP | 32 | 10.5000 | 1.443109 | 11.365 | 11.346 | 10.50 |
| 原始 BF16 | Norm | 65 | 0.0005 | 0.000000 | 5.724 | 3.528 | 5.00 |
| 原始 BF16 | Embedding | 1 | 0.9785 | 0.000000 | 0.026 | 0.013 | 1.00 |
| 原始 BF16 | LM_head | 1 | 0.9785 | 0.134486 | 0.707 | 0.747 | 32.00 |
| BF16 repo LoRA | Attention | 32 | 2.5508 | 0.781684 | 21.685 | 17.615 | 67.50 |
| BF16 repo LoRA | MLP | 32 | 10.5703 | 2.645700 | 34.123 | 33.500 | 231.00 |
| BF16 repo LoRA | Norm | 65 | 0.0005 | 0.000000 | 5.716 | 3.416 | 4.00 |
| BF16 repo LoRA | Embedding | 1 | 0.9785 | 0.000000 | 0.025 | 0.013 | 1.00 |
| BF16 repo LoRA | LM_head | 1 | 0.9785 | 0.134486 | 0.705 | 0.692 | 31.31 |
| BF16 matched adapter | Attention | 32 | 2.5508 | 0.781684 | 21.673 | 17.554 | 67.50 |
| BF16 matched adapter | MLP | 32 | 10.5703 | 1.452773 | 13.166 | 12.746 | 14.00 |
| BF16 matched adapter | Norm | 65 | 0.0005 | 0.000000 | 5.683 | 3.439 | 4.00 |
| BF16 matched adapter | Embedding | 1 | 0.9785 | 0.000000 | 0.025 | 0.012 | 1.00 |
| BF16 matched adapter | LM_head | 1 | 0.9785 | 0.134486 | 0.708 | 0.688 | 32.00 |
| v8（完整 Attention＋FP8 Up/Down） | Attention | 32 | 2.5508 | 0.781684 | 21.668 | 17.625 | 67.50 |
| v8（完整 Attention＋FP8 Up/Down） | MLP | 32 | 7.0725 | 1.452773 | 74.235 | 73.504 | 14.00 |
| v8（完整 Attention＋FP8 Up/Down） | Norm | 65 | 0.0005 | 0.000000 | 5.708 | 3.436 | 4.00 |
| v8（完整 Attention＋FP8 Up/Down） | Embedding | 1 | 0.9785 | 0.000000 | 0.027 | 0.013 | 1.00 |
| v8（完整 Attention＋FP8 Up/Down） | LM_head | 1 | 0.9785 | 0.134486 | 0.713 | 0.689 | 32.00 |
| FP8 Gate/Up/Down | Attention | 32 | 2.5508 | 0.781684 | 21.827 | 18.130 | 67.50 |
| FP8 Gate/Up/Down | MLP | 32 | 5.3242 | 1.452773 | 101.112 | 99.382 | 14.00 |
| FP8 Gate/Up/Down | Norm | 65 | 0.0005 | 0.000000 | 5.774 | 3.525 | 4.00 |
| FP8 Gate/Up/Down | Embedding | 1 | 0.9785 | 0.000000 | 0.025 | 0.013 | 1.00 |
| FP8 Gate/Up/Down | LM_head | 1 | 0.9785 | 0.134486 | 0.709 | 0.747 | 32.00 |


Norm 的 dispatch matmul FLOPs 為零，Norm 本身仍有 reduction、轉型、rsqrt 與乘法。65 個 RMSNorm 的逐元素 FLOPs 估值約為 136.332 million。模組級 CSV 保存此估值。


### Recovery 模組的 forward／backward kernel 時間


以下是 B=1、S=128、相同 Up/Down LoRA trainable scope 的實際 kernel busy duration。Backward 透過 autograd sequence number 歸屬，沒有把凍結邊界的 hook interval 當作完整反傳時間。Cross-entropy、loss 與少量 gradient accumulation kernel 可能歸屬 root 或未歸屬，這些部分保留在 raw attribution。


| 設定 | group | forward T FLOPs | backward T FLOPs | forward kernel ms | backward kernel ms |
| --- | --- | --- | --- | --- | --- |
| BF16 repo LoRA | Attention | 0.781684 | 69.234873 | 17.613 | 12.415 |
| BF16 repo LoRA | MLP | 2.645700 | 3.803194 | 33.431 | 46.315 |
| BF16 repo LoRA | Norm | 0.000000 | 0.000000 | 3.425 | 5.067 |
| BF16 repo LoRA | Embedding | 0.000000 | 0.000000 | 0.011 | 0.000 |
| BF16 repo LoRA | LM_head | 0.134486 | 0.134486 | 0.689 | 0.685 |
| BF16 matched adapter | Attention | 0.781684 | 32.719094 | 17.579 | 12.401 |
| BF16 matched adapter | MLP | 1.452773 | 1.432338 | 12.725 | 13.235 |
| BF16 matched adapter | Norm | 0.000000 | 0.000000 | 3.423 | 5.081 |
| BF16 matched adapter | Embedding | 0.000000 | 0.000000 | 0.011 | 0.000 |
| BF16 matched adapter | LM_head | 0.134486 | 0.134486 | 0.688 | 0.686 |
| v8（完整 Attention＋FP8 Up/Down） | Attention | 0.781684 | 32.719094 | 17.615 | 12.439 |
| v8（完整 Attention＋FP8 Up/Down） | MLP | 1.452773 | 1.432338 | 284.729 | 66.284 |
| v8（完整 Attention＋FP8 Up/Down） | Norm | 0.000000 | 0.000000 | 3.418 | 5.113 |
| v8（完整 Attention＋FP8 Up/Down） | Embedding | 0.000000 | 0.000000 | 0.011 | 0.000 |
| v8（完整 Attention＋FP8 Up/Down） | LM_head | 0.134486 | 0.134486 | 0.689 | 0.688 |
| FP8 Gate/Up/Down | Attention | 0.781684 | 32.719094 | 17.719 | 12.507 |
| FP8 Gate/Up/Down | MLP | 1.452773 | 1.432338 | 438.573 | 93.280 |
| FP8 Gate/Up/Down | Norm | 0.000000 | 0.000000 | 3.460 | 5.126 |
| FP8 Gate/Up/Down | Embedding | 0.000000 | 0.000000 | 0.011 | 0.000 |
| FP8 Gate/Up/Down | LM_head | 0.134486 | 0.134486 | 0.693 | 0.683 |




### 第一個 Transformer block 的細部例子


| 設定 | 模組 | weights MiB | matmul G FLOPs | isolated ms | 額外 peak MiB |
| --- | --- | --- | --- | --- | --- |
| 原始 BF16 | input_layernorm | 0.008 | 0.0000 | 0.0881 | 5.001 |
| 原始 BF16 | self_attn.q_proj | 32.000 | 4.2950 | 0.0568 | 1.000 |
| 原始 BF16 | self_attn.k_proj | 8.000 | 1.0737 | 0.0338 | 0.250 |
| 原始 BF16 | self_attn.v_proj | 8.000 | 1.0737 | 0.0338 | 0.250 |
| 原始 BF16 | self_attn.o_proj | 32.000 | 4.2950 | 0.0573 | 1.000 |
| 原始 BF16 | post_attention_layernorm | 0.008 | 0.0000 | 0.0886 | 5.001 |
| 原始 BF16 | mlp.gate_proj | 112.000 | 15.0324 | 0.1316 | 3.500 |
| 原始 BF16 | mlp.up_proj | 112.000 | 15.0324 | 0.1260 | 3.500 |
| 原始 BF16 | mlp.down_proj | 112.000 | 15.0324 | 0.1167 | 1.000 |
| BF16 matched adapter | input_layernorm | 0.008 | 0.0000 | 0.0865 | 4.001 |
| BF16 matched adapter | self_attn.q_proj | 32.500 | 9.6637 | 0.1833 | 65.000 |
| BF16 matched adapter | self_attn.k_proj | 8.312 | 2.4159 | 0.1137 | 16.250 |
| BF16 matched adapter | self_attn.v_proj | 8.312 | 2.4159 | 0.1132 | 16.250 |
| BF16 matched adapter | self_attn.o_proj | 32.500 | 9.6637 | 0.1838 | 65.000 |
| BF16 matched adapter | post_attention_layernorm | 0.008 | 0.0000 | 0.0860 | 4.001 |
| BF16 matched adapter | mlp.gate_proj | 112.000 | 15.0324 | 0.1249 | 3.500 |
| BF16 matched adapter | mlp.up_proj | 113.125 | 15.1834 | 0.1633 | 10.500 |
| BF16 matched adapter | mlp.down_proj | 113.125 | 15.1834 | 0.1439 | 3.000 |
| v8（完整 Attention＋FP8 Up/Down） | input_layernorm | 0.008 | 0.0000 | 0.0860 | 4.001 |
| v8（完整 Attention＋FP8 Up/Down） | self_attn.q_proj | 32.500 | 9.6637 | 0.1838 | 65.000 |
| v8（完整 Attention＋FP8 Up/Down） | self_attn.k_proj | 8.312 | 2.4159 | 0.1132 | 16.250 |
| v8（完整 Attention＋FP8 Up/Down） | self_attn.v_proj | 8.312 | 2.4159 | 0.1157 | 16.250 |
| v8（完整 Attention＋FP8 Up/Down） | self_attn.o_proj | 32.500 | 9.6637 | 0.1818 | 65.000 |
| v8（完整 Attention＋FP8 Up/Down） | post_attention_layernorm | 0.008 | 0.0000 | 0.0855 | 4.001 |
| v8（完整 Attention＋FP8 Up/Down） | mlp.gate_proj | 112.000 | 15.0324 | 0.1265 | 3.500 |
| v8（完整 Attention＋FP8 Up/Down） | mlp.up_proj | 57.180 | 15.1834 | 1.0097 | 10.500 |
| v8（完整 Attention＋FP8 Up/Down） | mlp.down_proj | 57.141 | 15.1834 | 1.2800 | 6.000 |
| FP8 Gate/Up/Down | input_layernorm | 0.008 | 0.0000 | 0.0870 | 4.001 |
| FP8 Gate/Up/Down | self_attn.q_proj | 32.500 | 9.6637 | 0.1843 | 65.000 |
| FP8 Gate/Up/Down | self_attn.k_proj | 8.312 | 2.4159 | 0.1152 | 16.250 |
| FP8 Gate/Up/Down | self_attn.v_proj | 8.312 | 2.4159 | 0.1142 | 16.250 |
| FP8 Gate/Up/Down | self_attn.o_proj | 32.500 | 9.6637 | 0.1833 | 65.000 |
| FP8 Gate/Up/Down | post_attention_layernorm | 0.008 | 0.0000 | 0.0901 | 4.001 |
| FP8 Gate/Up/Down | mlp.gate_proj | 56.055 | 15.0324 | 0.9677 | 3.500 |
| FP8 Gate/Up/Down | mlp.up_proj | 57.180 | 15.1834 | 1.0097 | 10.500 |
| FP8 Gate/Up/Down | mlp.down_proj | 57.141 | 15.1834 | 1.2790 | 6.000 |


完整 32 層，包括 decoder layer、q/k/v/o、gate/up/down、base_layer、LoRA 子模組、activation、norm、embedding、rotary 與 LM head 的原始資料，見 `module_metrics.csv` 和各個 `_modules.csv`／`_isolated.csv`。只有實際 forward 被呼叫的子模組會出現在資料中，repo materialized LoRA 的 A/B 透過 `.weight` 直接計算，故其 A/B 模組本身沒有 forward event。父／子模組的 inclusive FLOPs、storage、時間不可全部相加。


## Kernel 與 memory attribution


`*_operators.csv` 保存 CPU 端 ATen 與 module region 的 count、CPU time、附著 GPU time、net allocator bytes。`*_kernels.csv` 保存 CUDA kernel 名稱、呼叫次數與 duration。`*_trace.json.gz` 是可解壓後用 Perfetto／Chrome trace viewer 檢視的原始時間線。彙總的 kernel busy 使用 trace 中 `cat=kernel` 的實際 kernel events，藉 CUDA runtime／driver launch correlation 回查 CPU module region。Backward 再以 autograd sequence number 對應 forward owner。GPU tracing annotations 另有同名事件，已排除，避免覆蓋 CPU region 或重複計入 kernel。


| 設定 | scope | CUDA event/kernel count | busy sum ms | kernel names |
| --- | --- | --- | --- | --- |
| 原始 BF16 | inference | 1398 | 23.093 | 28 |
| BF16 repo LoRA | inference | 2326 | 55.574 | 31 |
| BF16 repo LoRA | recovery | 5280 | 120.573 | 57 |
| BF16 matched adapter | inference | 2358 | 34.780 | 35 |
| BF16 matched adapter | recovery | 5313 | 66.753 | 61 |
| v8（完整 Attention＋FP8 Up/Down） | inference | 2358 | 95.617 | 37 |
| v8（完整 Attention＋FP8 Up/Down） | recovery | 6907 | 391.912 | 73 |
| FP8 Gate/Up/Down | inference | 2358 | 122.162 | 37 |
| FP8 Gate/Up/Down | recovery | 7669 | 572.980 | 73 |


`allocator_delta_bytes` 與 profiler net memory 可以為負值，代表該 region 釋放了先前 tensor。它們不是 allocation traffic 或局部 peak。局部 peak 使用移除 profiling hooks 後、實際 captured inputs 的 isolated forward 重新 reset peak 量測。各模組 isolated peak 的 baseline 包含既存 model 與 captured inputs，因此此欄只報該呼叫額外需要的 allocated memory，不能加總成模型峰值。Reserved memory 會包含 caching allocator 保留區，也另存於 inference summary。


`_modules.csv` 的 CUDA hook intervals 在 FLOPs dispatch instrumentation 下包含較多 Python enqueue 間隙，供追蹤呼叫階層。報告的模組 latency 使用 isolated 與 profiler kernel busy 數據。Backward hook interval 在 frozen-input 邊界可能於 output gradient 到達時就結束，因此此欄也不作實際 module backward latency 的結論。整體 backward latency 使用無 hooks 的正式量測，模組 backward FLOPs 來自 dispatch。`module_metrics.csv` 的 `profiler_backward_kernel_busy_us` 則使用 sequence／launch correlation 歸屬實際 kernels，未能歸屬的部分明列在 `_module_kernel_attribution.csv` 和 `trace_validation.json`。


## 一次性量化與校準 overhead


| 操作 | 形狀／tokens | 實測秒數 | 額外 peak GiB |
| --- | --- | --- | --- |
| joint_clipping_25_pairs_one_mlp | 128 | 0.2515 | 0.8908 |
| joint_clipping_25_pairs_one_mlp | 512 | 0.2461 | 0.9318 |


| 設定 | 操作 | 實測秒數 |
| --- | --- | --- |
| 原始 BF16 | pretrained load + transfer | 2.7143 |
| BF16 repo LoRA | pretrained load + transfer | 2.6721 |
| BF16 matched adapter | pretrained load + transfer | 2.7113 |
| v8（完整 Attention＋FP8 Up/Down） | pretrained load + transfer | 2.9865 |
| v8（完整 Attention＋FP8 Up/Down） | all_layers_fp8_quantize_pack | 0.3917 |
| FP8 Gate/Up/Down | pretrained load + transfer | 3.2312 |
| FP8 Gate/Up/Down | all_layers_fp8_quantize_pack | 0.5044 |


單 block clipping 測試實際呼叫 production `calibrate_ffn`，遍歷 5×5 clipping grid，包含實際的 Gate、adapter 與 FP8 reference forward。這些輸入為 synthetic hidden activations，校準誤差只作數值檢查。


全模型 conversion timing 包含逐層 FP8 quantize／pack。Production v8 另外收集 guide activations，做 25-pair FFN 校準，再進行最多 100 次 Up/Down LoRA recovery。完整準備成本需加上資料收集、校準、recovery 與評估時間。


單 block、128 tokens 校準為 0.251 秒。若僅按 32 blocks 線性外推，約為 8.0 秒；這是外推值，未包含資料收集、搬移、Attention 搜尋與實際各層差異。


單 block、512 tokens 校準為 0.246 秒。若僅按 32 blocks 線性外推，約為 7.9 秒；這是外推值，未包含資料收集、搬移、Attention 搜尋與實際各層差異。


## 歷史資料


先前含 Attention factorization 的量測與舊任務 compression records，已移至 [legacy_attention_factorization](legacy_attention_factorization/README.md)。它們不屬於目前 v8 的主比較。



## 驗證、限制與重現


各 variant 的程序均正常結束，summary 覆蓋四種 prefill shape、兩種 decode context、三種 training shape，以及 B=1、S=128／512 的逐模組 inference 與 S=128 的 training dispatch。量測中 loss 有檢查 finite。`run_status.json` 記錄程序退出碼與已捕捉的執行秒數，補跑的 matched adapter 程序未另捕捉整體 wall duration。


這次使用可重現的 synthetic tokens，clipping 固定 1，LoRA 正常初始化並經短暫 warmup updates，因此數值分佈與 task-trained checkpoint 不同。量測未包含 task accuracy evaluation。Latency、memory 的結論適用於此實作、架構、shapes、backend、GPU 與訓練 scope。NLG 按既有指示在 BF16 訓練與評估後結束。本報告的 v8／recovery 對應 reasoning 的 FFN 量化與 recovery 路徑。


BF16 全參數訓練分別列出只有 backward 與包含 AdamW 的兩種 scope。LoRA training 也包含 AdamW。CPU RSS 是各 variant 主 profiling 程序的 host 高水位，包含載入模型和 profiling，不能視為穩態訓練 host memory。GPU 數據沒有包含其他程序、driver 保留與 CPU shadows，亦未測多 GPU communication、磁碟 checkpoint I/O、gradient checkpointing、mixed-precision master weights或 optimizer offload。


| 設定 | host peak RSS GiB |
| --- | --- |
| 原始 BF16 | 5.426 |
| BF16 repo LoRA | 5.426 |
| BF16 matched adapter | 5.426 |
| v8（完整 Attention＋FP8 Up/Down） | 5.425 |
| FP8 Gate/Up/Down | 5.426 |


重現需在相同環境設定 GPU1，完整量測約為各 variant 執行秒數加總，包含 profiler 與 warmup。下列命令會重寫本資料夾的同名結果。


```bash
cd /workspace/P78123011/MediaTek_2026_LoRA
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
/dataspace/P78123011/miniconda3/envs/py31014/bin/python logs/stripv8/overhead/benchmark.py
/dataspace/P78123011/miniconda3/envs/py31014/bin/python logs/stripv8/overhead/make_report.py
```


### 檔案索引


| 檔案 | 內容 |
| --- | --- |
| [inference_summary.csv](inference_summary.csv) | 各 variant／shape 的無 instrumentation forward latency、memory、throughput |
| [training_summary.csv](training_summary.csv) | forward、backward、optimizer、gradient、optimizer state、training peak |
| [decode_summary.csv](decode_summary.csv) | KV-cache per-token latency 與 memory |
| [analytical_workloads.csv](analytical_workloads.csv) | 不同 prefill／decode shapes 的邏輯 FLOPs、tile padding 與解碼工作量 |
| [module_metrics.csv](module_metrics.csv) | 所有層各模組的 FLOPs、storage、isolated latency／peak 與 profiler attribution |
| [group_metrics.csv](group_metrics.csv) | Attention、MLP、Norm、Embedding、LM head 分組 |
| `*_summary.json` | raw timing samples、p95、stdev、phase configuration 與 memory |
| `*_flops.json` | forward／forward+backward 每個 module 與 operator 的 dispatch FLOPs |
| `*_isolated.csv` | 每個實際被呼叫的 layer 子模組獨立 forward samples 與局部 peak |
| `*_operators.csv`、`*_kernels.csv`、`*_trace.json.gz` | operator、CUDA kernel 與原始時間線 |
| [preparation.json](preparation.json) | 25-pair FFN joint calibration overhead |
| [legacy_attention_factorization](legacy_attention_factorization/README.md) | 排除於 v8 主比較的歷史實驗 |
| [validation.json](validation.json) | 案例覆蓋、samples、source hash、分組加 RoPE 的 FLOPs 守恆檢查 |
| [trace_validation.json](trace_validation.json) | 實際 kernel 歸屬與總時間守恆檢查 |
| `*_module_kernel_attribution.csv`、`*_kernel_launch_attribution.csv` | forward／backward kernel 歸屬及各次 launch 的直接 owner |
| [environment.json](environment.json)、[source_sha256.json](source_sha256.json) | 環境、硬體、來源 hash |
| [benchmark.py](benchmark.py)、[process_traces.py](process_traces.py)、[make_report.py](make_report.py) | 可重現量測與報告產生程式 |
# STRIPv9 GPU1 overhead 實測報告


## ver9 對應與量測範圍


目前標準 ver9 reasoning／generation 入口為 BF16 LoRA fit 與評估後結束。這次將該路徑標為 **bf16_lora／ver9 fit-only**。**v9_quantized** 是明確呼叫 Gate／Up／Down 共享 exponent 量化與 recovery 計算的實驗路徑。兩者分開呈現，讀取 GPU2 的標準 reasoning run 時應對照 fit-only 組。


本次沿用前次工作負載，以同一份 pretrained Llama-3-8B causal LM、rank-32 adapters、synthetic tokens、SDPA 和固定 shapes 衡量 overhead。GPU2 reasoning 使用 sequence-classification head，因此本報告的 causal LM latency、loss 與全部 token logits 工作量，需按此差異解讀。所有組別皆使用完整 Attention。


B=1、S=128 時，共享 exponent 的 forward 為 **106.964 ms**，FP8 E4M3FN 全 MLP 為 **120.269 ms**，兩者比值為 **0.889×**。兩種格式量化相同的三個 projection，靜態 storage 均為 **9.833 GiB**。


相對 matched BF16 adapter，共享 exponent forward 為 **3.144×**，推論 peak 由 **15.155** 變為 **9.909 GiB**。Up/Down LoRA scope 的完整 training step 為 **777.711 ms**，相對 matched BF16 為 **7.961×**，training peak 為 **34.328 GiB**。


相對同範圍 E4M3FN，共享 exponent recovery step 為 **1.362×**，峰值增加 **0.327 GiB**。差異主要出現在 training forward，兩者分別為 **666.739** 與 **459.181 ms**；backward 分別為 **109.967** 與 **110.844 ms**。


## 環境與比較組


| 項目 | 設定 |
| --- | --- |
| 量測起始 Asia/Taipei | 2026-12-02 17:38:22 +0800 |
| GPU | NVIDIA A100 80GB PCIe |
| CUDA_VISIBLE_DEVICES | 1 |
| Torch / CUDA | 2.7.0+cu118 / 11.8 |
| Transformers / Triton | 4.56.1 / 3.3.0 |
| 模型 | meta-llama/Meta-Llama-3-8B |
| 架構 | 32 layers，D=4096，F=14336，32 Q heads／8 KV heads，vocab=128256 |
| 計算 | BF16；SDPA；FP32 reference 停用 TF32 |
| LoRA | rank 32、alpha 64，Q/K/V/O/Up/Down |
| Inference shapes | 1×128、1×512、4×128、1×2048；use_cache=False，所有位置 logits |
| Decode | context 128／512，32 tokens，略過前 4，重複 2 輪，共 56 samples |
| Timing | forward 3 warmups＋12 samples；training 2 warmups＋5 samples |
| Training | 單一 microbatch，無 gradient accumulation／gradient checkpointing，eval-mode deterministic forward |
| AdamW | lr 2e-5，weight decay 0，BF16 parameters／states，無 FP32 master copy |
| Memory | GiB=2^30 bytes，PyTorch allocated／peak allocated；reserved 另存 |
| 執行隔離 | 每組獨立程序依序使用實體 GPU1；GPU2 同時有 reasoning 任務，未鎖 GPU clocks |


| variant | 對應 |
| --- | --- |
| bf16_plain | 原始 BF16，無 adapters |
| bf16_lora | 標準 ver9 fit-only 的 repo LoRA 算法 |
| bf16_matched_adapter | BF16 Gate/Up/Down，Up/Down 使用與量化組一致的 B(Ax) |
| mlp_fp8_all | Gate/Up/Down E4M3FN，兩個 FP8 bytes／int16 word |
| v9_quantized | Gate/Up/Down shared E4＋兩組 sign/magnitude5／int16 word |


Repo LoRA 的 Up/Down 原本每次 forward 會建立 `B @ A` dense ΔW，再做 `linear(x, ΔW)`。PackedLoRA 使用 `B(Ax)`。Matched BF16 組隔離這項 adapter 實作差異，Attention 的 repo LoRA 在各含 adapter 組中保持相同。Gate 量化組皆為 frozen backbone，recovery scope 只更新 Up/Down adapters。


## 整體 inference latency 與 memory


正式時間量測未安裝 FLOPs counter 或逐模組 hooks。GPU event intervals 包含實際 stream 等待 CPU enqueue 的間隙，wall time 則包含同步的端到端呼叫時間。


| 設定 | B | S | GPU median ms | p95 ms | wall ms | tokens/s | storage GiB | peak GiB | 額外 peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 原始 BF16 | 1 | 128 | 21.509 | 22.657 | 21.531 | 5945.0 | 14.958 | 14.998 | 0.032 |
| 原始 BF16 | 1 | 512 | 51.932 | 53.108 | 51.955 | 9854.6 | 14.958 | 15.092 | 0.127 |
| 原始 BF16 | 4 | 128 | 51.795 | 52.046 | 51.819 | 9880.5 | 14.958 | 15.092 | 0.127 |
| 原始 BF16 | 1 | 2048 | 183.847 | 193.377 | 183.883 | 11137.5 | 14.958 | 15.471 | 0.506 |
| ver9 fit-only／repo LoRA | 1 | 128 | 54.711 | 60.497 | 54.735 | 2338.5 | 15.079 | 15.317 | 0.231 |
| ver9 fit-only／repo LoRA | 1 | 512 | 99.272 | 103.031 | 99.297 | 5156.2 | 15.079 | 15.349 | 0.262 |
| ver9 fit-only／repo LoRA | 4 | 128 | 98.429 | 102.282 | 98.479 | 5199.1 | 15.079 | 15.348 | 0.262 |
| ver9 fit-only／repo LoRA | 1 | 2048 | 295.306 | 299.260 | 295.335 | 6934.5 | 15.079 | 15.592 | 0.506 |
| BF16 matched adapter | 1 | 128 | 34.022 | 36.026 | 34.045 | 3759.7 | 15.079 | 15.155 | 0.069 |
| BF16 matched adapter | 1 | 512 | 69.968 | 71.968 | 69.992 | 7315.1 | 15.079 | 15.214 | 0.127 |
| BF16 matched adapter | 4 | 128 | 69.507 | 71.460 | 69.532 | 7363.6 | 15.079 | 15.214 | 0.127 |
| BF16 matched adapter | 1 | 2048 | 228.912 | 251.239 | 228.940 | 8945.6 | 15.079 | 15.592 | 0.506 |
| E4M3FN Gate/Up/Down | 1 | 128 | 120.269 | 122.094 | 120.295 | 1064.1 | 9.833 | 9.909 | 0.069 |
| E4M3FN Gate/Up/Down | 1 | 512 | 404.115 | 407.858 | 404.146 | 1266.9 | 9.833 | 9.967 | 0.127 |
| E4M3FN Gate/Up/Down | 4 | 128 | 404.648 | 407.350 | 404.707 | 1265.1 | 9.833 | 9.967 | 0.127 |
| E4M3FN Gate/Up/Down | 1 | 2048 | 1597.084 | 1602.501 | 1597.130 | 1282.3 | 9.833 | 10.346 | 0.506 |
| ver9 shared-exponent Gate/Up/Down | 1 | 128 | 106.964 | 108.027 | 106.991 | 1196.4 | 9.833 | 9.909 | 0.069 |
| ver9 shared-exponent Gate/Up/Down | 1 | 512 | 360.125 | 362.886 | 360.154 | 1421.6 | 9.833 | 9.967 | 0.127 |
| ver9 shared-exponent Gate/Up/Down | 4 | 128 | 360.087 | 362.200 | 360.118 | 1421.8 | 9.833 | 9.967 | 0.127 |
| ver9 shared-exponent Gate/Up/Down | 1 | 2048 | 1424.797 | 1426.213 | 1424.848 | 1437.3 | 9.833 | 10.346 | 0.506 |


![Inference comparison](inference_comparison.png)


### KV-cache decode


每輪先做 prefill，之後每次 forward 產生一個 token，KV 長度隨步數增長。Peak 包含 model、cache 與 decode 暫存。


| 設定 | 初始 context | median ms/token | p95 ms/token | tokens/s | peak GiB |
| --- | --- | --- | --- | --- | --- |
| 原始 BF16 | 128 | 20.009 | 20.324 | 49.98 | 14.985 |
| 原始 BF16 | 512 | 19.952 | 20.052 | 50.12 | 15.053 |
| ver9 fit-only／repo LoRA | 128 | 47.265 | 47.352 | 21.16 | 15.325 |
| ver9 fit-only／repo LoRA | 512 | 47.406 | 47.452 | 21.09 | 15.391 |
| BF16 matched adapter | 128 | 33.030 | 33.466 | 30.28 | 15.169 |
| BF16 matched adapter | 512 | 32.965 | 33.192 | 30.34 | 15.235 |
| E4M3FN Gate/Up/Down | 128 | 39.744 | 39.813 | 25.16 | 9.923 |
| E4M3FN Gate/Up/Down | 512 | 39.936 | 39.970 | 25.04 | 9.989 |
| ver9 shared-exponent Gate/Up/Down | 128 | 39.235 | 39.401 | 25.49 | 9.923 |
| ver9 shared-exponent Gate/Up/Down | 512 | 38.940 | 39.133 | 25.68 | 9.989 |


## Training overhead


`lora_all` 對應初始 fit，更新 Q/K/V/O/Up/Down LoRA。`recovery` 僅更新 Up/Down LoRA，是量化 runtime 的比較 scope，標準 ver9 runner 不會自動執行此階段。`full_backward` 為原始模型全參數反傳，`full_adamw` 再加完整 AdamW step。不同 scope 的 trainable parameter 數量與 optimizer 成本需分開解讀。


| 設定 | scope | B | S | forward ms | backward ms | AdamW ms | 總 GPU ms | wall ms | peak GiB | state GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 原始 BF16 | full_backward | 1 | 128 | 24.240 | 47.267 | 0.003 | 71.269 | 71.295 | 29.968 | 0.000 |
| 原始 BF16 | full_backward | 1 | 512 | 54.328 | 103.319 | 0.003 | 157.289 | 157.315 | 30.058 | 0.000 |
| 原始 BF16 | full_backward | 4 | 128 | 53.557 | 101.718 | 0.003 | 155.113 | 155.140 | 30.058 | 0.000 |
| 原始 BF16 | full_adamw | 1 | 128 | 24.625 | 47.324 | 202.112 | 273.969 | 273.998 | 75.222 | 29.915 |
| 原始 BF16 | full_adamw | 1 | 512 | 51.154 | 104.675 | 202.355 | 358.285 | 358.314 | 75.314 | 29.915 |
| 原始 BF16 | full_adamw | 4 | 128 | 50.758 | 103.660 | 202.238 | 356.650 | 356.680 | 75.314 | 29.915 |
| ver9 fit-only／repo LoRA | lora_all | 1 | 128 | 56.063 | 78.251 | 1.948 | 136.265 | 136.292 | 25.749 | 0.242 |
| ver9 fit-only／repo LoRA | lora_all | 1 | 512 | 106.001 | 146.285 | 1.995 | 254.433 | 254.462 | 28.462 | 0.242 |
| ver9 fit-only／repo LoRA | lora_all | 4 | 128 | 105.009 | 145.548 | 1.992 | 252.549 | 252.578 | 28.462 | 0.242 |
| ver9 fit-only／repo LoRA | recovery | 1 | 128 | 56.326 | 64.592 | 1.012 | 121.841 | 121.867 | 25.858 | 0.141 |
| ver9 fit-only／repo LoRA | recovery | 1 | 512 | 105.849 | 127.820 | 1.022 | 234.994 | 235.021 | 28.453 | 0.141 |
| ver9 fit-only／repo LoRA | recovery | 4 | 128 | 105.911 | 127.445 | 1.025 | 234.454 | 234.483 | 28.453 | 0.141 |
| BF16 matched adapter | recovery | 1 | 128 | 46.434 | 49.074 | 2.424 | 97.689 | 97.719 | 18.572 | 0.141 |
| BF16 matched adapter | recovery | 1 | 512 | 71.128 | 72.692 | 1.021 | 145.398 | 145.425 | 21.161 | 0.141 |
| BF16 matched adapter | recovery | 4 | 128 | 70.489 | 71.649 | 1.015 | 143.202 | 143.229 | 21.161 | 0.141 |
| E4M3FN Gate/Up/Down | recovery | 1 | 128 | 459.181 | 110.844 | 1.006 | 570.860 | 570.893 | 34.001 | 0.141 |
| E4M3FN Gate/Up/Down | recovery | 1 | 512 | 772.601 | 384.115 | 1.006 | 1157.111 | 1157.151 | 36.478 | 0.141 |
| E4M3FN Gate/Up/Down | recovery | 4 | 128 | 773.554 | 382.577 | 1.008 | 1157.630 | 1157.669 | 36.478 | 0.141 |
| ver9 shared-exponent Gate/Up/Down | recovery | 1 | 128 | 666.739 | 109.967 | 1.005 | 777.711 | 777.745 | 34.328 | 0.141 |
| ver9 shared-exponent Gate/Up/Down | recovery | 1 | 512 | 977.600 | 382.089 | 1.002 | 1360.834 | 1360.875 | 36.477 | 0.141 |
| ver9 shared-exponent Gate/Up/Down | recovery | 4 | 128 | 976.177 | 382.017 | 1.006 | 1359.686 | 1359.728 | 36.477 | 0.141 |


![Training comparison](training_comparison.png)


### Saved tensors、gradients 與 optimizer


| 設定 | scope | trainable values | gradient GiB | saved 非持久 storage GiB |
| --- | --- | --- | --- | --- |
| 原始 BF16 | full_backward | 8,030,261,248 | 14.958 | 0.831 |
| 原始 BF16 | full_adamw | 8,030,261,248 | 14.958 | 0.831 |
| ver9 fit-only／repo LoRA | lora_all | 65,011,712 | 0.121 | 10.218 |
| ver9 fit-only／repo LoRA | recovery | 37,748,736 | 0.070 | 10.035 |
| BF16 matched adapter | recovery | 37,748,736 | 0.070 | 3.145 |
| E4M3FN Gate/Up/Down | recovery | 37,748,736 | 0.070 | 23.707 |
| ver9 shared-exponent Gate/Up/Down | recovery | 37,748,736 | 0.070 | 23.707 |


Saved storage 是整個 forward 保存過的非持久 tensors 去重總量，包含 activations、dense ΔW 和解碼權重，並非 live-range peak，不能與其他欄相加當成峰值。量化 recovery 用 differentiable reference，將 BF16-rounded operands 提升為 FP32 做兩路乘加；輸入梯度所需的浮點權重及暫存會改變 peak。


## FLOPs 與 tile overhead


每個 multiply-add 計 2 FLOPs。Dispatch 計數包括 GEMM／BMM／SDPA，補上 GQA head 維度，並加回自訂 Triton kernel 的 logical matmul。SDPA 採 dense-equivalent S×S 計數，實際 causal kernel 可略過上三角。位元操作、所有轉型、逐元素與解碼 exp2 沒有全部換算成此 FLOPs 欄，不能將其解讀為硬體指令總量。


| 設定 | scope | S | forward T FLOPs | backward T FLOPs | 合計 T FLOPs |
| --- | --- | --- | --- | --- | --- |
| 原始 BF16 | inference | 128 | 1.929783 | 0.000000 | 1.929783 |
| 原始 BF16 | inference | 512 | 7.822209 | 0.000000 | 7.822209 |
| 原始 BF16 | full_backward | 128 | 1.929783 | 3.863860 | 5.793642 |
| 原始 BF16 | full_adamw | 128 | 1.929783 | 3.863860 | 5.793642 |
| ver9 fit-only／repo LoRA | inference | 128 | 3.561870 | 0.000000 | 3.561870 |
| ver9 fit-only／repo LoRA | inference | 512 | 13.371307 | 0.000000 | 13.371307 |
| ver9 fit-only／repo LoRA | lora_all | 128 | 3.561870 | 5.193958 | 8.755828 |
| ver9 fit-only／repo LoRA | recovery | 128 | 3.561870 | 4.624203 | 8.186073 |
| BF16 matched adapter | inference | 128 | 2.368943 | 0.000000 | 2.368943 |
| BF16 matched adapter | inference | 512 | 9.321153 | 0.000000 | 9.321153 |
| BF16 matched adapter | recovery | 128 | 2.368943 | 2.253348 | 4.622291 |
| E4M3FN Gate/Up/Down | inference | 128 | 2.368943 | 0.000000 | 2.368943 |
| E4M3FN Gate/Up/Down | inference | 512 | 9.321153 | 0.000000 | 9.321153 |
| E4M3FN Gate/Up/Down | recovery | 128 | 2.368943 | 2.253348 | 4.622291 |
| ver9 shared-exponent Gate/Up/Down | inference | 128 | 2.368943 | 0.000000 | 2.368943 |
| ver9 shared-exponent Gate/Up/Down | inference | 512 | 9.321153 | 0.000000 | 9.321153 |
| ver9 shared-exponent Gate/Up/Down | recovery | 128 | 2.368943 | 2.253348 | 4.622291 |


對 T=B×S，dense projection 為 $2TN_{in}N_{out}$ FLOPs，三個 MLP backbone 合計 $6TDF$。兩個量化組保留完整 shapes，因此 logical matmul FLOPs 相同。低秩 update 為 $2Tr(N_{in}+N_{out})$，repo materialized update 為 $2rN_{in}N_{out}+2TN_{in}N_{out}$，另有 scale 和加總。RMSNorm 的估計為每 row $4D+2$ 次操作，另存於模組資料；dispatch matmul 為零仍有 reduction／rsqrt／乘法成本。


### Packed tile 與 decode


兩種 kernel 皆使用 BM=16、BN=32、BK=32。Prefill 的 M 是 16 的整數倍，單 token decode 仍執行 M=16 的 tile，因此 packed projection 的 padded matmul 量為 logical 的 16 倍。此倍率只適用 packed projections。每個 M tile 重新處理對應權重的解碼與 scale，實際 DRAM traffic 還受 cache 影響。


| 設定 | 工作負載 | logical G FLOPs | packed logical G FLOPs | packed padded G FLOPs | 解碼 lanes ×10⁹ |
| --- | --- | --- | --- | --- | --- |
| 原始 BF16 | prefill | 1929.783 | 0.000 | 0.000 | 0.000 |
| 原始 BF16 | decode_after_128 | 15.077 | 0.000 | 0.000 | 0.000 |
| ver9 fit-only／repo LoRA | prefill | 3561.870 | 0.000 | 0.000 | 0.000 |
| ver9 fit-only／repo LoRA | decode_after_128 | 351.695 | 0.000 | 0.000 | 0.000 |
| BF16 matched adapter | prefill | 2368.943 | 0.000 | 0.000 | 0.000 |
| BF16 matched adapter | decode_after_128 | 103.736 | 0.000 | 0.000 | 0.000 |
| E4M3FN Gate/Up/Down | prefill | 2368.943 | 1443.109 | 1443.109 | 45.097 |
| E4M3FN Gate/Up/Down | decode_after_128 | 103.736 | 11.274 | 180.389 | 5.637 |
| ver9 shared-exponent Gate/Up/Down | prefill | 2368.943 | 1443.109 | 1443.109 | 45.097 |
| ver9 shared-exponent Gate/Up/Down | decode_after_128 | 103.736 | 11.274 | 180.389 | 5.637 |


## Attention／MLP／Norm 與其他分組


以下為 B=1、S=128。分組只加總互不包含的頂層 modules。`isolated sum` 為獨立呼叫各模組 median 的總和，`kernel busy` 是實際 CUDA kernel durations 的加總，兩者與端到端 latency 有不同計量範圍。額外 peak 欄為該 group 最大單模組 isolated peak，無法直接相加為整體 peak。RoPE 的個別 isolated 呼叫未另外捕捉，提供 trace kernel 與 storage 數據。


| 設定 | group | 數量 | storage GiB | forward T FLOPs | isolated sum ms | kernel busy ms | 最大額外 peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 原始 BF16 | Attention | 32 | 2.50000 | 0.352187 | 10.357 | 7.096 | 4.500 |
| 原始 BF16 | MLP | 32 | 10.50000 | 1.443109 | 11.324 | 11.349 | 10.500 |
| 原始 BF16 | Norm | 65 | 0.00050 | 0.000000 | 5.703 | 3.522 | 5.001 |
| 原始 BF16 | Embedding | 1 | 0.97852 | 0.000000 | 0.025 | 0.013 | 1.000 |
| 原始 BF16 | LM_head | 1 | 0.97852 | 0.134486 | 0.710 | 0.747 | 32.000 |
| 原始 BF16 | RoPE | 1 | 0.00000 | 0.000000 | — | 0.039 | — |
| ver9 fit-only／repo LoRA | Attention | 32 | 2.55078 | 0.781684 | 21.776 | 17.642 | 67.500 |
| ver9 fit-only／repo LoRA | MLP | 32 | 10.57031 | 2.645700 | 34.168 | 33.567 | 231.000 |
| ver9 fit-only／repo LoRA | Norm | 65 | 0.00050 | 0.000000 | 5.757 | 3.421 | 4.001 |
| ver9 fit-only／repo LoRA | Embedding | 1 | 0.97852 | 0.000000 | 0.026 | 0.013 | 1.000 |
| ver9 fit-only／repo LoRA | LM_head | 1 | 0.97852 | 0.134486 | 0.704 | 0.686 | 31.312 |
| ver9 fit-only／repo LoRA | RoPE | 1 | 0.00000 | 0.000000 | — | 0.036 | — |
| BF16 matched adapter | Attention | 32 | 2.55078 | 0.781684 | 21.698 | 17.548 | 67.500 |
| BF16 matched adapter | MLP | 32 | 10.57031 | 1.452773 | 13.258 | 12.744 | 14.000 |
| BF16 matched adapter | Norm | 65 | 0.00050 | 0.000000 | 5.703 | 3.434 | 4.001 |
| BF16 matched adapter | Embedding | 1 | 0.97852 | 0.000000 | 0.026 | 0.012 | 1.000 |
| BF16 matched adapter | LM_head | 1 | 0.97852 | 0.134486 | 0.710 | 0.691 | 32.000 |
| BF16 matched adapter | RoPE | 1 | 0.00000 | 0.000000 | — | 0.037 | — |
| E4M3FN Gate/Up/Down | Attention | 32 | 2.55078 | 0.781684 | 21.711 | 18.089 | 67.500 |
| E4M3FN Gate/Up/Down | MLP | 32 | 5.32422 | 1.452773 | 101.034 | 99.346 | 14.000 |
| E4M3FN Gate/Up/Down | Norm | 65 | 0.00050 | 0.000000 | 5.742 | 3.528 | 4.001 |
| E4M3FN Gate/Up/Down | Embedding | 1 | 0.97852 | 0.000000 | 0.025 | 0.013 | 1.000 |
| E4M3FN Gate/Up/Down | LM_head | 1 | 0.97852 | 0.134486 | 0.710 | 0.744 | 32.000 |
| E4M3FN Gate/Up/Down | RoPE | 1 | 0.00000 | 0.000000 | — | 0.040 | — |
| ver9 shared-exponent Gate/Up/Down | Attention | 32 | 2.55078 | 0.781684 | 21.757 | 18.136 | 67.500 |
| ver9 shared-exponent Gate/Up/Down | MLP | 32 | 5.32422 | 1.452773 | 87.772 | 86.268 | 14.500 |
| ver9 shared-exponent Gate/Up/Down | Norm | 65 | 0.00050 | 0.000000 | 5.713 | 3.520 | 4.001 |
| ver9 shared-exponent Gate/Up/Down | Embedding | 1 | 0.97852 | 0.000000 | 0.025 | 0.013 | 1.000 |
| ver9 shared-exponent Gate/Up/Down | LM_head | 1 | 0.97852 | 0.134486 | 0.707 | 0.745 | 32.000 |
| ver9 shared-exponent Gate/Up/Down | RoPE | 1 | 0.00000 | 0.000000 | — | 0.039 | — |


### Recovery 的模組級 forward／backward


| 設定 | group | forward T FLOPs | backward T FLOPs | forward kernel ms | backward kernel ms |
| --- | --- | --- | --- | --- | --- |
| ver9 fit-only／repo LoRA | Attention | 0.781684 | 69.234873 | 17.628 | 12.401 |
| ver9 fit-only／repo LoRA | MLP | 2.645700 | 3.803194 | 33.531 | 46.222 |
| ver9 fit-only／repo LoRA | Norm | 0.000000 | 0.000000 | 3.423 | 5.071 |
| ver9 fit-only／repo LoRA | Embedding | 0.000000 | 0.000000 | 0.011 | 0.000 |
| ver9 fit-only／repo LoRA | LM_head | 0.134486 | 0.134486 | 0.690 | 0.663 |
| ver9 fit-only／repo LoRA | RoPE | 0.000000 | 0.000000 | 0.038 | 0.000 |
| BF16 matched adapter | Attention | 0.781684 | 32.719094 | 17.569 | 12.393 |
| BF16 matched adapter | MLP | 1.452773 | 1.432338 | 12.736 | 13.216 |
| BF16 matched adapter | Norm | 0.000000 | 0.000000 | 3.425 | 5.086 |
| BF16 matched adapter | Embedding | 0.000000 | 0.000000 | 0.011 | 0.000 |
| BF16 matched adapter | LM_head | 0.134486 | 0.134486 | 0.691 | 0.672 |
| BF16 matched adapter | RoPE | 0.000000 | 0.000000 | 0.037 | 0.000 |
| E4M3FN Gate/Up/Down | Attention | 0.781684 | 32.719094 | 17.694 | 12.399 |
| E4M3FN Gate/Up/Down | MLP | 1.452773 | 1.432338 | 437.674 | 92.452 |
| E4M3FN Gate/Up/Down | Norm | 0.000000 | 0.000000 | 3.457 | 5.088 |
| E4M3FN Gate/Up/Down | Embedding | 0.000000 | 0.000000 | 0.011 | 0.000 |
| E4M3FN Gate/Up/Down | LM_head | 0.134486 | 0.134486 | 0.694 | 0.680 |
| E4M3FN Gate/Up/Down | RoPE | 0.000000 | 0.000000 | 0.037 | 0.000 |
| ver9 shared-exponent Gate/Up/Down | Attention | 0.781684 | 32.719094 | 17.692 | 12.389 |
| ver9 shared-exponent Gate/Up/Down | MLP | 1.452773 | 1.432338 | 651.125 | 92.341 |
| ver9 shared-exponent Gate/Up/Down | Norm | 0.000000 | 0.000000 | 3.426 | 5.089 |
| ver9 shared-exponent Gate/Up/Down | Embedding | 0.000000 | 0.000000 | 0.012 | 0.000 |
| ver9 shared-exponent Gate/Up/Down | LM_head | 0.134486 | 0.134486 | 0.689 | 0.681 |
| ver9 shared-exponent Gate/Up/Down | RoPE | 0.000000 | 0.000000 | 0.037 | 0.000 |


### 第一個 block 細部例子


| 設定 | 模組 | storage MiB | G FLOPs | isolated ms | 額外 peak MiB |
| --- | --- | --- | --- | --- | --- |
| BF16 matched adapter | input_layernorm | 0.008 | 0.0000 | 0.0886 | 4.001 |
| BF16 matched adapter | self_attn.q_proj | 32.500 | 9.6637 | 0.1853 | 65.000 |
| BF16 matched adapter | self_attn.k_proj | 8.312 | 2.4159 | 0.1142 | 16.250 |
| BF16 matched adapter | self_attn.v_proj | 8.312 | 2.4159 | 0.1152 | 16.250 |
| BF16 matched adapter | self_attn.o_proj | 32.500 | 9.6637 | 0.1853 | 65.000 |
| BF16 matched adapter | post_attention_layernorm | 0.008 | 0.0000 | 0.0870 | 4.001 |
| BF16 matched adapter | mlp.gate_proj | 112.000 | 15.0324 | 0.1249 | 3.500 |
| BF16 matched adapter | mlp.up_proj | 113.125 | 15.1834 | 0.1638 | 10.500 |
| BF16 matched adapter | mlp.down_proj | 113.125 | 15.1834 | 0.1449 | 3.000 |
| E4M3FN Gate/Up/Down | input_layernorm | 0.008 | 0.0000 | 0.0870 | 4.001 |
| E4M3FN Gate/Up/Down | self_attn.q_proj | 32.500 | 9.6637 | 0.1828 | 65.000 |
| E4M3FN Gate/Up/Down | self_attn.k_proj | 8.312 | 2.4159 | 0.1142 | 16.250 |
| E4M3FN Gate/Up/Down | self_attn.v_proj | 8.312 | 2.4159 | 0.1142 | 16.250 |
| E4M3FN Gate/Up/Down | self_attn.o_proj | 32.500 | 9.6637 | 0.1828 | 65.000 |
| E4M3FN Gate/Up/Down | post_attention_layernorm | 0.008 | 0.0000 | 0.0876 | 4.001 |
| E4M3FN Gate/Up/Down | mlp.gate_proj | 56.055 | 15.0324 | 0.9661 | 3.500 |
| E4M3FN Gate/Up/Down | mlp.up_proj | 57.180 | 15.1834 | 1.0081 | 10.500 |
| E4M3FN Gate/Up/Down | mlp.down_proj | 57.141 | 15.1834 | 1.2728 | 6.000 |
| ver9 shared-exponent Gate/Up/Down | input_layernorm | 0.008 | 0.0000 | 0.0876 | 4.001 |
| ver9 shared-exponent Gate/Up/Down | self_attn.q_proj | 32.500 | 9.6637 | 0.1833 | 65.000 |
| ver9 shared-exponent Gate/Up/Down | self_attn.k_proj | 8.312 | 2.4159 | 0.1152 | 16.250 |
| ver9 shared-exponent Gate/Up/Down | self_attn.v_proj | 8.312 | 2.4159 | 0.1132 | 16.250 |
| ver9 shared-exponent Gate/Up/Down | self_attn.o_proj | 32.500 | 9.6637 | 0.1828 | 65.000 |
| ver9 shared-exponent Gate/Up/Down | post_attention_layernorm | 0.008 | 0.0000 | 0.0886 | 4.001 |
| ver9 shared-exponent Gate/Up/Down | mlp.gate_proj | 56.055 | 15.0324 | 0.7916 | 3.500 |
| ver9 shared-exponent Gate/Up/Down | mlp.up_proj | 57.180 | 15.1834 | 0.8330 | 10.500 |
| ver9 shared-exponent Gate/Up/Down | mlp.down_proj | 57.141 | 15.1834 | 1.2268 | 6.000 |


全部 32 層與子模組見 `module_metrics.csv`。父子 inclusive storage／FLOPs／time 不能全部相加。Repo LoRA 的 A/B `.weight` 直接參與 B@A，A/B 子模組本身沒有 forward event，相關計算歸屬 wrapper。


### Kernel 呼叫數與工作量


| 設定 | scope | kernel count | kernel busy ms | kernel names |
| --- | --- | --- | --- | --- |
| 原始 BF16 | inference | 1398 | 23.104 | 28 |
| ver9 fit-only／repo LoRA | inference | 2326 | 55.671 | 31 |
| ver9 fit-only／repo LoRA | recovery | 5280 | 120.562 | 57 |
| BF16 matched adapter | inference | 2358 | 34.771 | 35 |
| BF16 matched adapter | recovery | 5313 | 66.722 | 61 |
| E4M3FN Gate/Up/Down | inference | 2358 | 122.086 | 37 |
| E4M3FN Gate/Up/Down | recovery | 7669 | 571.077 | 73 |
| ver9 shared-exponent Gate/Up/Down | inference | 2358 | 109.046 | 37 |
| ver9 shared-exponent Gate/Up/Down | recovery | 9301 | 784.368 | 75 |


兩個量化組的 inference kernel 數量相同。Reference recovery 的 word 解碼與暫存處理由 PyTorch operations 執行，共享 exponent 的 kernel 呼叫數較多。逐次 launch 的直接 owner 與每個 module 的 forward／backward 歸屬均已保存，可對照額外 training forward 時間。


## 一次性量化與三路校準成本


兩種格式皆以相同 Gate／Up／Down 5×5×5 clipping 搜尋、相同 synthetic hidden inputs 測試，direct runtime 調用不包含 Attention pruning。記錄的 reconstruction error 是本次 synthetic FFN calibration 數值，不代表任務準確率。


| 格式 | tokens | 125 candidates 秒數 | 額外 peak GiB | 最佳 Gate/Up/Down clip | NMSE |
| --- | --- | --- | --- | --- | --- |
| fp8_all_three | 128 | 0.6948 | 1.0900 | [0.99, 1.0, 0.995] | 0.001824982 |
| shared_all_three | 128 | 0.9878 | 2.0744 | [1.0, 1.0, 1.0] | 0.0008541512 |
| fp8_all_three | 512 | 1.0246 | 1.2189 | [0.99, 0.99, 0.99] | 0.001814931 |
| shared_all_three | 512 | 1.3850 | 2.2033 | [1.0, 1.0, 1.0] | 0.0008525991 |
| fp8_all_three | 2048 | 2.4230 | 1.7580 | [0.995, 1.0, 0.99] | 0.001815637 |
| shared_all_three | 2048 | 2.7778 | 2.7424 | [1.0, 1.0, 1.0] | 0.0008478168 |


| 設定 | 操作 | 秒數 |
| --- | --- | --- |
| 原始 BF16 | load + transfer | 2.6613 |
| ver9 fit-only／repo LoRA | load + transfer | 2.6669 |
| BF16 matched adapter | load + transfer | 2.6162 |
| E4M3FN Gate/Up/Down | load + transfer | 2.6865 |
| E4M3FN Gate/Up/Down | all_layers_fp8_quantize_pack | 0.4925 |
| ver9 shared-exponent Gate/Up/Down | load + transfer | 2.6707 |
| ver9 shared-exponent Gate/Up/Down | all_layers_shared_exponent_quantize_pack | 1.0762 |


在同一個 block 的 2048 synthetic tokens 上，最佳 shared-exponent NMSE 為 0.0008478168，E4M3FN 為 0.001815637，相對降低 53.30%。此結論限於該 FFN calibration sample，沒有推論 task accuracy。



Conversion timing 為全模型逐層 quantize／pack。校準 timing 是一個真實尺寸 MLP block，逐 block 釋放候選與快取。線性乘 32 只能作外推，完整 runtime 還需 guide 收集、CPU/GPU 搬移、search／official 評估與 recovery。以下為 32 blocks 的純校準時間外推。


| 格式 | tokens | 32 blocks 外推秒數 |
| --- | --- | --- |
| fp8_all_three | 128 | 22.23 |
| shared_all_three | 128 | 31.61 |
| fp8_all_three | 512 | 32.79 |
| shared_all_three | 512 | 44.32 |
| fp8_all_three | 2048 | 77.54 |
| shared_all_three | 2048 | 88.89 |


## 計量定義、限制與驗證


主要 latency 使用無 instrumentation 的 run。逐模組 hook intervals 在 FLOPs tracing 下含有額外 CPU enqueue 間隙，保留於 raw modules CSV 供階層追蹤；報告採用 isolated calls 和 trace kernel busy。Backward kernel 透過 autograd sequence number 回查 forward owner，再由 CUDA runtime／driver launch correlation 歸屬，排除同名 GPU annotation 的重複計數。未歸屬部分保留在 attribution 與 `trace_validation.json`。


Module allocator delta／net bytes 允許為負值，表示 region 釋放先前分配。Isolated peak 以 reset_peak_memory_stats 測量，baseline 包含已存在的模型與 captured inputs，僅報額外 allocated memory。Reserved memory 含 caching allocator 保留，未當成 active peak。GPU 數據不包含 driver、其他程序及 CPU shadows。


各組 quantized overhead 的 clipping 固定 1，LoRA 正常初始化並經短暫 warmup updates；沒有套用既有 task-trained adapters。兩種三矩陣量化格式的靜態 bytes 與 logical FLOPs 相同，差異集中於編碼、解碼、量化誤差與執行路徑。實測性能和精度結論限於本架構、dtype、backend、GPU、shapes 與 scope，無 task accuracy 或全任務訓練總時數結論。


完整 BF16 AdamW 的 state 沿用 BF16 參數精度，未包含 FP32 master weights。Host peak RSS 包含模型載入、量化與 profiler，不等於穩態 host training memory。GPU2 任務與系統排程可能影響 tail latency，故保留所有 raw samples、p95 與 stdev。


| 設定 | host peak RSS GiB |
| --- | --- |
| 原始 BF16 | 5.426 |
| ver9 fit-only／repo LoRA | 5.426 |
| BF16 matched adapter | 5.426 |
| E4M3FN Gate/Up/Down | 5.426 |
| ver9 shared-exponent Gate/Up/Down | 5.426 |


驗證涵蓋五組設定、四種 prefill shapes、兩種 decode context、三種 training shapes、17 份 forward／training 模組 profiles 與 9 份 kernel traces。檢查 timing sample 數量、finite loss、分組 FLOPs 守恆、兩種量化格式的 storage／logical FLOPs 一致，以及量測來源 hash。


## 資料與重現


| 檔案 | 內容 |
| --- | --- |
| [environment.json](environment.json) | GPU1、軟體、架構、seed、fit-only／quantized 對應 |
| [inference_summary.csv](inference_summary.csv) | forward latency、throughput、storage、allocated／reserved memory |
| [training_summary.csv](training_summary.csv) | forward／backward／AdamW latency、gradient／state、training peak |
| [decode_summary.csv](decode_summary.csv) | KV-cache per-token latency 與 memory |
| [module_metrics.csv](module_metrics.csv) | 所有 Transformer modules 的 FLOPs、memory、forward／backward kernel time |
| [group_metrics.csv](group_metrics.csv) | Attention、MLP、Norm、Embedding、LM head、RoPE 分組 |
| [flops_summary.csv](flops_summary.csv)、[analytical_workloads.csv](analytical_workloads.csv) | logical FLOPs、tile padding、decode 工作量 |
| [preparation.json](preparation.json) | 兩種格式的 125 組三路校準時間、peak、NMSE |
| `*_summary.json`、`*_flops.json` | raw samples、operator FLOPs 與 saved tensors |
| `*_isolated.csv`、`*_operators.csv`、`*_kernels.csv` | 逐模組獨立呼叫、operator 與真正 CUDA kernels |
| `*_trace.json.gz`、`*_kernel_launch_attribution.csv` | 原始時間線與 launch／module 歸屬 |
| [validation.json](validation.json)、[trace_validation.json](trace_validation.json) | 覆蓋、FLOPs、kernel 時間守恆與來源核對 |
| [measurement_source_sha256.json](measurement_source_sha256.json)、`source_snapshot/` | 實測時來源 hash 與完整來源快照 |
| [benchmark.py](benchmark.py)、[make_report.py](make_report.py)、[process_traces.py](process_traces.py) | 重現與報告產生程式 |


量測 helper 沿用 `logs/stripv8/overhead/benchmark.py`，來源 hash 與 snapshot 已保存。以下命令會重寫 ver9 overhead 同名數據。


```bash
cd /workspace/P78123011/MediaTek_2026_LoRA
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
/dataspace/P78123011/miniconda3/envs/py31014/bin/python logs/stripv9/overhead/benchmark.py
MPLCONFIGDIR=/tmp/stripv9-overhead-mpl /dataspace/P78123011/miniconda3/envs/py31014/bin/python logs/stripv9/overhead/make_report.py
```

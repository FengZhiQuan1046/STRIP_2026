# STRIPv10 inference、training 與離線壓縮 overhead 報告

量測時間：`2026-12-02 19:50:32 +0800`；GPU1 `NVIDIA A100 80GB PCIe`。完整原始檔與重現程式均在本目錄。

## 主要結果（B=1，S=512）

| 方法 | 模型儲存 GiB | 推論 peak GiB | prefill GPU ms | 對 BF16 latency ratio | decode ms/token |
| --- | --- | --- | --- | --- | --- |
| 原始 BF16（無 adapter） | 14.958 | 15.092 | 52.314 | 1.000× | 20.014 |
| BF16 LoRA r16（v10 訓練階段） | 15.018 | 15.288 | 98.727 | 1.887× | 46.997 |
| 僅 MLP INT8（folded） | 9.711 | 9.872 | 63.958 | 1.223× | 28.613 |
| v10 INT8+（folded） | 7.974 | 8.134 | 66.609 | 1.273× | 37.457 |

相較原始 BF16，v10 的模型儲存減少 **46.7%**，S=512 prefill latency 增加 **27.3%**，context=512 decode latency 增加 **87.2%**。本次量測顯示目前實作能省儲存空間，但沒有達成「相對原始 BF16 不增加 latency」。完整矩陣維度與 logical dense FLOPs 保持相同；INT8 儲存不等同使用原生 INT8 GEMM，此路徑仍以 BF16 dot 計算，並增加解包、scaling 與暫存處理。

以上數值來自此輪獨立量測；此處不沿用 GEPQ 文件中的準確率、容量或速度。 ver10 能否加速必須分開看 prefill 與 decode，不能由權重縮小推導 latency 一定下降。

## 比較範圍與實際方法

模型為 Meta-Llama-3-8B causal LM，32 層、hidden 4096、FFN 14336、Q heads 32、KV heads 8、vocab 128256。模型和 logits head 均保持完整維度。所有方法使用 BF16 activations、SDPA、eager execution，無 torch.compile 或 CUDA Graphs。LoRA 為 Q/K/V/O/Up/Down，rank 16、alpha 64，與 GPU2 本次 NLG 啟動設定一致。

| variant | 內容 |
| --- | --- |
| bf16_plain | 原始 BF16，無 adapter 推論；另量 full backward 和 full AdamW 參考。 |
| bf16_lora | repo 普通 BF16 LoRA；是 ver10 壓縮前真正的 fit 路徑。 |
| mlp_int8_only | Up/Down 合併 LoRA，再與 Gate 一同用校準 clips 存 INT8；Attention 合併後維持 BF16，embedding/head/norm BF16。 |
| v10_int8plus | GEPQ M2–M8 無剪枝版本：folded Gate/Up/Down、Q/K/V/O 與 token embedding INT8，head/norm BF16。 |

這是 overhead 實驗：載入原始 pretrained 權重、fresh zero-B LoRA，以固定 seed 25252 產生 token IDs。不是 GPU2 尚未完成的 NLG 訓練 checkpoint，也不量測準確率。zero-B 不會移除 repo adapter 的運算；folding 後的有效 dense 權重與原始 BF16 相同，因此 BF16 是對應的無 adapter 計算基準。

MLP-only 與 ver10 使用相同 M6/M7 FFN clipping manifest，隔離 Attention/embedding INT8 的額外影響。MLP-only 是純量化對照，沒有 recovery 或額外 LoRA branches。這次 INT8 是 signed integer，並非 ver8 的 FP8 或 ver9 的 shared exponent。

## 重複次數、shape 與 timing

Prefill shapes：(1,128)、(1,512)、(4,128)、(1,2048)。每組 3 warmups + 12 measurements，保存全部 samples、median、p95、stdev。CUDA events 的 elapsed time 是 GPU stream 區間（可能含 host enqueue gaps）；wall time 另外保存。吞吐以 wall median 計算。

Decode：context 128/512，各 2 次、每次生成 32 tokens，捨棄前 4 tokens，使用真實 KV cache；只量每次單 token forward，不含 prefill、sampling 與完整 tokenizer/generate pipeline。表中 p95 由原始 sample 分布計算。

| 方法 | batch | seq | GPU median ms | GPU p95 ms | wall median ms | tokens/s | peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 原始 BF16（無 adapter） | 1 | 128 | 21.773 | 22.718 | 21.797 | 5872.4 | 14.998 |
| 原始 BF16（無 adapter） | 1 | 512 | 52.314 | 52.799 | 52.340 | 9782.2 | 15.092 |
| 原始 BF16（無 adapter） | 4 | 128 | 51.963 | 52.607 | 51.988 | 9848.4 | 15.092 |
| 原始 BF16（無 adapter） | 1 | 2048 | 184.447 | 187.331 | 184.486 | 11101.1 | 15.471 |
| BF16 LoRA r16（v10 訓練階段） | 1 | 128 | 54.266 | 60.039 | 54.295 | 2357.5 | 15.257 |
| BF16 LoRA r16（v10 訓練階段） | 1 | 512 | 98.727 | 104.490 | 98.768 | 5183.8 | 15.288 |
| BF16 LoRA r16（v10 訓練階段） | 4 | 128 | 98.165 | 102.813 | 98.203 | 5213.7 | 15.288 |
| BF16 LoRA r16（v10 訓練階段） | 1 | 2048 | 295.086 | 298.311 | 295.130 | 6939.3 | 15.532 |
| 僅 MLP INT8（folded） | 1 | 128 | 33.461 | 35.070 | 33.483 | 3822.8 | 9.840 |
| 僅 MLP INT8（folded） | 1 | 512 | 63.958 | 64.551 | 63.986 | 8001.8 | 9.872 |
| 僅 MLP INT8（folded） | 4 | 128 | 63.350 | 63.793 | 63.379 | 8078.4 | 9.872 |
| 僅 MLP INT8（folded） | 1 | 2048 | 196.287 | 197.762 | 196.325 | 10431.7 | 10.225 |
| v10 INT8+（folded） | 1 | 128 | 36.256 | 36.515 | 36.281 | 3528.0 | 8.103 |
| v10 INT8+（folded） | 1 | 512 | 66.609 | 67.133 | 66.635 | 7683.7 | 8.134 |
| v10 INT8+（folded） | 4 | 128 | 65.902 | 66.796 | 65.927 | 7766.2 | 8.134 |
| v10 INT8+（folded） | 1 | 2048 | 199.053 | 200.344 | 199.091 | 10286.7 | 8.487 |

![Inference latency and memory](inference_comparison.png)

## 訓練成本：只量真正會執行的階段

ver10 的訓練是量化前 BF16 LoRA；量化後權重是 frozen integer buffers，正式流程沒有 backward、optimizer 或 recovery。因此不對 v10 deployed INT8 模型虛構可訓練參數或硬跑 recovery。MLP-only 同樣視為部署格式，training 欄不適用。

以下量測 7 steps，捨棄前 2 steps；分開記錄 loss forward、backward、optimizer CUDA events 與完整 wall time。無 gradient checkpointing；full_backward 不配置 optimizer，full_adamw 與 lora_all 使用 AdamW、lr 2e-5。這是單個 microbatch 的成本，並非 NLG 的 gradient accumulation=8、資料載入、週期評估與 2000-step 完整總耗時。

| 方法／scope | batch | seq | trainable M | forward ms | backward ms | optimizer ms | wall ms | peak GiB | optimizer GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 原始 BF16（無 adapter） / full_backward | 1 | 128 | 8030.26 | 24.948 | 47.499 | 0.003 | 72.470 | 29.967 | 0.000 |
| 原始 BF16（無 adapter） / full_backward | 1 | 512 | 8030.26 | 53.513 | 104.383 | 0.003 | 157.574 | 30.058 | 0.000 |
| 原始 BF16（無 adapter） / full_backward | 4 | 128 | 8030.26 | 53.843 | 103.085 | 0.003 | 156.342 | 30.058 | 0.000 |
| 原始 BF16（無 adapter） / full_adamw | 1 | 128 | 8030.26 | 25.115 | 47.530 | 202.327 | 274.863 | 75.222 | 29.915 |
| 原始 BF16（無 adapter） / full_adamw | 1 | 512 | 8030.26 | 51.713 | 104.846 | 202.525 | 359.321 | 75.313 | 29.915 |
| 原始 BF16（無 adapter） / full_adamw | 4 | 128 | 8030.26 | 50.860 | 103.441 | 202.669 | 357.546 | 75.313 | 29.915 |
| BF16 LoRA r16（v10 訓練階段） / lora_all | 1 | 128 | 32.51 | 55.749 | 82.297 | 1.390 | 139.638 | 25.568 | 0.121 |
| BF16 LoRA r16（v10 訓練階段） / lora_all | 1 | 512 | 32.51 | 104.740 | 149.798 | 1.458 | 256.135 | 28.281 | 0.121 |
| BF16 LoRA r16（v10 訓練階段） / lora_all | 4 | 128 | 32.51 | 104.234 | 149.382 | 1.453 | 255.129 | 28.280 | 0.121 |

![Training latency and memory](training_comparison.png)

這裡測得的是 repo 目前的 LoRA forward/backward，包含其 B@A materialization，不能視為所有標準低秩 LoRA 實作的共同成本。

## 離線壓縮：實際跑全部 32 層

guide 為 16×128 synthetic tokens，最多 2048 tokens/層；先記錄原始 BF16 LoRA FFN outputs。實測 capture + FFN calibration + Attention + embedding 合計 **14.759 秒**（不含模型載入）。

Up/Down 先在 FP32 合併 W0+sBA，以 5×5 組 clip 最小化完整 FFN-output NMSE；固定兩者後用 5 個候選選 Gate。Grid={1,.995,.99,.98,.95}，誤差相同時取較大 clip。這是 coordinate search，不是 5³ 的同時聯合搜尋。Attention 依來源先將合併權重 round 到 BF16，再按 weight MSE 選 INT8 clip；embedding clip=1。所有步驟 no_grad。

| 操作 | seconds | baseline GiB | peak GiB | incremental GiB |
| --- | --- | --- | --- | --- |
| capture_original_bf16_ffn_targets_16x128 | 2.795 | 15.018 | 15.257 | 0.238 |
| fold_and_clip_all_qkvo_by_weight_mse | 0.813 | 9.745 | 9.979 | 0.234 |
| quantize_token_embedding | 0.569 | 8.471 | 14.342 | 5.872 |

逐層 FFN 搜尋時間、peak memory、候選勝出 clips 與 NMSE 都在 [preparation.json](preparation.json)。peak 是當下模型已逐步替換後的 allocated memory，不是每層彼此可直接相加的獨立額外記憶體。正式 NLG guide 的長度分布不同，這個壓縮時間不能直接當成真實 NLG 任務的校準耗時。

## Transformer 內部模組與 Attention／MLP／Norm 聚合

每個 named module 保存 static storage、input/output bytes、saved tensor references、forward/backward FLOPs、CUDA-event inclusive/exclusive latency。另對捕捉的實際 inputs 作 2 warmups + 6 isolated forwards，記錄每個 module 的獨立 latency 與 incremental peak。這些模組重播與 profiler 不納入上面的無 hook end-to-end latency。

下表為 S=128 inference 的邊界模組聚合；Attention 每層 self_attn，MLP 每層 mlp，Norm 為 65 個 RMSNorm。不將容器和子模組重複累加。kernel busy time 由實際 CUDA launch correlation 歸屬，與 isolated latency sum 及 end-to-end latency 有不同意義。

| 方法 | group | count | storage GiB | GEMM+Attention GFLOPs | kernel busy ms | isolated sum ms |
| --- | --- | --- | --- | --- | --- | --- |
| 原始 BF16（無 adapter） | Attention | 32 | 2.5000 | 352.187 | 7.100 | 10.339 |
| 原始 BF16（無 adapter） | MLP | 32 | 10.5000 | 1443.109 | 11.342 | 11.327 |
| 原始 BF16（無 adapter） | Norm | 65 | 0.0005 | 0.000 | 3.526 | 5.564 |
| 原始 BF16（無 adapter） | Embedding | 1 | 0.9785 | 0.000 | 0.013 | 0.024 |
| 原始 BF16（無 adapter） | LM_head | 1 | 0.9785 | 134.486 | 0.746 | 0.711 |
| 原始 BF16（無 adapter） | RoPE | 1 | 0.0000 | 0.000 | 0.038 | N/A |
| BF16 LoRA r16（v10 訓練階段） | Attention | 32 | 2.5254 | 738.734 | 17.508 | 21.598 |
| BF16 LoRA r16（v10 訓練階段） | MLP | 32 | 10.5352 | 2525.441 | 33.393 | 33.983 |
| BF16 LoRA r16（v10 訓練階段） | Norm | 65 | 0.0005 | 0.000 | 3.408 | 5.709 |
| BF16 LoRA r16（v10 訓練階段） | Embedding | 1 | 0.9785 | 0.000 | 0.013 | 0.027 |
| BF16 LoRA r16（v10 訓練階段） | LM_head | 1 | 0.9785 | 134.486 | 0.690 | 0.709 |
| BF16 LoRA r16（v10 訓練階段） | RoPE | 1 | 0.0000 | 0.000 | 0.037 | N/A |
| 僅 MLP INT8（folded） | Attention | 32 | 2.5000 | 352.187 | 6.613 | 10.545 |
| 僅 MLP INT8（folded） | MLP | 32 | 5.2539 | 1443.109 | 22.301 | 24.121 |
| 僅 MLP INT8（folded） | Norm | 65 | 0.0005 | 0.000 | 3.404 | 5.584 |
| 僅 MLP INT8（folded） | Embedding | 1 | 0.9785 | 0.000 | 0.012 | 0.025 |
| 僅 MLP INT8（folded） | LM_head | 1 | 0.9785 | 134.486 | 0.696 | 0.707 |
| 僅 MLP INT8（folded） | RoPE | 1 | 0.0000 | 0.000 | 0.037 | N/A |
| v10 INT8+（folded） | Attention | 32 | 1.2512 | 352.187 | 9.109 | 18.137 |
| v10 INT8+（folded） | MLP | 32 | 5.2539 | 1443.109 | 22.441 | 24.027 |
| v10 INT8+（folded） | Norm | 65 | 0.0005 | 0.000 | 3.415 | 5.662 |
| v10 INT8+（folded） | Embedding | 1 | 0.4897 | 0.000 | 0.057 | 0.146 |
| v10 INT8+（folded） | LM_head | 1 | 0.9785 | 134.486 | 0.698 | 0.712 |
| v10 INT8+（folded） | RoPE | 1 | 0.0000 | 0.000 | 0.037 | N/A |

完整 q/k/v/o、gate/up/down、layer、norm、embedding、LM head 資料見 [module_metrics.csv](module_metrics.csv)。訓練 S=128 的 module forward/backward FLOPs、backward event 時間、saved activations 也在此表；真實 backward kernel 歸屬另見 bf16_plain_s128_full_backward_module_kernel_attribution.csv、bf16_lora_s128_lora_all_module_kernel_attribution.csv。

## FLOPs 定義與驗證

一次 multiply+add=2 FLOPs。PyTorch FlopCounterMode 計 GEMM，GQA SDPA 自訂 QK/PV 與 backward recomputation 公式。FLOPs 表以矩陣乘法與 Attention 計算為主，整數取位、memory loads、scale、SiLU/Norm、softmax、loss 與 AdamW 不混成同一個完整 FLOP 數。Norm/SiLU 另有近似 elementwise FLOPs 欄位，並非完整全部 elementwise 操作量。

v10 在 M>16 時先解包成暫時 BF16 weight，再呼叫 F.linear；dispatch 已看得到 GEMM，不能像前版隱藏 Triton GEMM 再加一次。此次 large-token profiler 的補加 FLOPs 必須為 0，並驗證 MLP-only、v10 和 BF16 的 dense forward FLOPs 相等。小 token fused kernels 則用完整矩陣 logical FLOPs；實際 tile padding、split-K、重複載入與整數解碼不是 logical FLOPs。M≤16 時沿用 GEPQ fused 路徑，一次讀 INT16 解兩個 signed INT8，Up 使用兩個 accumulator，Down 使用 split-K=8；BF16 operands 做 dot、FP32 累加後再乘 row scale。這和 M>16 先把每個權重 dequantize 並 round 到 BF16 的算術有些微差異，不能宣稱跨兩種路徑 bit-identical。

| 方法 | seq | scope | forward TFLOPs | backward TFLOPs | saved nonpersistent GiB |
| --- | --- | --- | --- | --- | --- |
| 原始 BF16（無 adapter） | 128 | inference | 1.929783 | 0.000000 | 0.0000 |
| 原始 BF16（無 adapter） | 512 | inference | 7.822209 | 0.000000 | 0.0000 |
| 原始 BF16（無 adapter） | 128 | full_backward | 1.929783 | 3.863860 | 0.8313 |
| 原始 BF16（無 adapter） | 128 | full_adamw | 1.929783 | 3.863860 | 0.8313 |
| BF16 LoRA r16（v10 訓練階段） | 128 | inference | 3.398661 | 0.000000 | 0.0000 |
| BF16 LoRA r16（v10 訓練階段） | 512 | inference | 13.208098 | 0.000000 | 0.0000 |
| BF16 LoRA r16（v10 訓練階段） | 128 | lora_all | 3.398661 | 4.867540 | 10.2180 |
| 僅 MLP INT8（folded） | 128 | inference | 1.929783 | 0.000000 | 0.0000 |
| 僅 MLP INT8（folded） | 512 | inference | 7.822209 | 0.000000 | 0.0000 |
| v10 INT8+（folded） | 128 | inference | 1.929783 | 0.000000 | 0.0000 |
| v10 INT8+（folded） | 512 | inference | 7.822209 | 0.000000 | 0.0000 |

分析式 `2*T*Σ(out*in)+4*layers*hidden*B*Q*KV+128*T` 用於無 adapter 的 dense 模型（最後一項為 shared RoPE frequency BMM）；repo LoRA 另加每次 forward 的 `2*r*Σadapter(out*in)` materialization 與對輸入的第二次完整矩陣乘法。兩種長度的分析值與 dispatcher profile 交叉驗證，prefill/decode 的數值在 [analytical_workloads.csv](analytical_workloads.csv)。

## 記憶體與速度的解讀限制

模型儲存量按 unique tensor storage 去重，包含 parameters/buffers、INT16 words、FP32 row scales；它是實際配置的 persistent storage bytes，並非單算參數個數。兩個 INT8 共用 INT16，scale 額外占空間。BF16 activations、完整 untied BF16 LM head、norm 與 KV cache 仍存在，因此整個 causal LM 不會剛好縮成一半。

Allocated baseline、peak、incremental peak、reserved 分開記錄；PyTorch allocator 數值不等於 nvidia-smi 的程序總顯存。解包的暫時 BF16 dense weight會提高當前 projection 的 peak，但 forward 後不保留完整 BF16 cache。saved_tensor_reference_bytes 可以因相同 tensor 多次被引用而重複，unique_saved_nonpersistent_bytes 才是去重後保存的非持久 storage；後者也包含 autograd 暫存，不只是使用者可見 activation。

CPU/GPU profiling 會擾動時間；hook 的 inclusive latency 不能直接當成純 kernel busy time，模組間 overlap、容器包含關係也使逐列相加不一定等於 end-to-end。其他 GPU 上另有實驗，雖然 GPU1 獨立，CPU、I/O、功耗與溫度仍可能影響結果；量測未鎖頻。每個 variant 使用新 process，GPU 計時先 warmup；offline packing 可含首次 kernel compilation/autotuning，推論表則不含首次 compilation。

## 檔案索引與重現

| 檔案 | 用途 |
| --- | --- |
| environment.json、measurement_source_sha256.json、source_snapshot/ | 環境與量測啟動時的來源快照；報告程式在讀取數據後修訂，最終版本另記 report_source_sha256.json |
| inference_summary.csv、decode_summary.csv、relative_overhead.csv | 無 hook 推論、decode 與相對 overhead |
| training_summary.csv、flops_summary.csv | 訓練時間／記憶體／矩陣 FLOPs |
| module_metrics.csv、group_metrics.csv | 全部 named modules 與群組聚合 |
| preparation.json、validation.json、coverage_validation.json、trace_validation.json | 實際校準與一致性檢查 |
| *_operators.csv、*_kernels.csv、*_trace.json.gz | 原始算子／kernel／Chrome traces |
| *_summary.json、*_modules.csv、*_isolated.csv、*_flops.json | 逐 variant 原始 samples／模組資料 |
| benchmark.py、measurement_core.py、make_report.py、process_traces.py | 量測與報告重現程式 |

```bash
cd /workspace/P78123011/MediaTek_2026_LoRA
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
/dataspace/P78123011/miniconda3/envs/py31014/bin/python logs/stripv10/meta-llama--Meta-Llama-3-8B/overhead/benchmark.py
```
同名輸出會被覆寫。
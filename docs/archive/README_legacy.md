# Interpretable_LoRA

本專案的執行架構已對齊 `KVcache_LoRA_MoE`：使用由 FisherMoE 移植的 runner、本地 PEFT mapping/config/tuner 與模型實作。支援 `lora`、`molora`（別名 `lora_moe`），以及 reasoning／code／generation 使用的 `stripv3`。


```text
run_reasoning.py          # FisherMoE-style Accelerator classification loop
run_glue.py               # 同一結構，使用 GLUE schemas / metrics
run_generation.py         # GSM8K / CNN-DailyMail generation loop
run_code.py               # 原 code-task workflow，尚未做完整 benchmark 驗證
fisher_runtime.py         # CLI、local adapter injection、儲存／載入、metrics
models/
  mapping.py              # LORA / MOLORA 註冊
  peft.py                 # 本地 PeftAdapterMixin
  peft_types.py
  lora_config.py
  lora_layer.py
  lora_model.py
  lora_moe_layer.py
  lora_moe_model.py
  tuners_utils.py
  modeling_*.py
  configuration_*.py
cmd/
  lora_reasoning/run.sh
  lora_moe_reasoning/run.sh
  lora_glue/run.sh
  lora_moe_glue/run.sh
  lora_generation/run.sh
  lora_moe_generation/run.sh
```

舊的簡化 `runner.py`、`lora_cli.py`、`models/common.py` 已移除。每個 cmd 目錄只保留一個 `run.sh`，所有 dataset 與超參數使用 associative arrays 集中管理，沒有逐 dataset／逐模型入口。

## 執行

```bash
pip install -r requirements.txt
bash cmd/lora_reasoning/run.sh
bash cmd/lora_moe_reasoning/run.sh
TASKS="arcc arce boolq" GPU_ID=1 bash cmd/lora_reasoning/run.sh
TASKS=boolq bash cmd/lora_moe_reasoning/run.sh --max_train_steps 2 --eval_steps 1 --skip_plot
```

Shell 預設 `meta-llama/Meta-Llama-3-8B`、rank=32、alpha=64、seed=25252；MoE 使用 experts=8、topk=2。Reasoning 預設執行 hellaswag、obqa、piqa、siqa、winogrande，完整八個任務的表格使用最新提供的數值。GLUE／generation 表格為起始設定。

可用 `MODEL_NAME_OR_PATH`、`TASKS`、`GPU_ID`、`RANK`、`SEEDS`、`PYTHON_BIN`、`PROJECT_DIR` 覆寫。輸出路徑按 task/rank/seed/run 分開，避免多個 dataset 覆蓋同一份 checkpoint。

Python 入口例子：

```bash
python run_reasoning.py --model_name_or_path /path/to/llama \
  --task_name boolq --mode lora --output_dir outputs/boolq_lora
python run_generation.py --model_name_or_path /path/to/llama \
  --dataset_name gsm8k --mode molora --output_dir outputs/gsm8k_molora
```

使用 FisherMoE 的 benchmark schema；本地資料用 `--train_file` 與 `--validation_file` 分別指定。例如 BoolQ 使用 `passage/question/answer`，SST-2 使用 `sentence/label`，GSM8K 使用 `question/answer`。這與先前通用 `prompt/response` 介面不同。

## Checkpoint 與驗證

目前 runner 儲存自訂 `adapter.pt`、`run_config.json` 與 tokenizer。使用 `--adapter_path PATH --action predict` 重新載入；結構參數與 backbone 來源從該 run config 還原。必須保留同一份原始 backbone。這不會還原 optimizer/scheduler，也不是官方 `PeftModel.from_pretrained` 格式；先前不同參數命名的 checkpoint 需要遷移。分類 head 直接訓練並一同儲存。

已用隨機小型 Llama 驗證 LoRA 與 MoE 的 reasoning、GLUE、generation 訓練、儲存和重載推論，以及 expert 梯度和停用 adapter。沒有啟動正式大模型訓練。

```bash
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -v
```

目前共享環境存在既有的 `fsspec` distribution metadata 錯誤；驗證只在測試程序中覆寫 metadata，沒有修改已安裝套件。

檔案來源與必要的本地調整見 [models/STRUCTURE_PORT.md](../../models/STRUCTURE_PORT.md)。

## STRIPv3 任務梯度選擇與精簡日誌（2026-10-30）

`gpu2_predictions.sh` 現在以獨立版本前綴 `stripv3_taskgrad_fp32_proxy_predictions` 啟動，加入 `--stripv3_gain_selection task_gradient --stripv3_screening proxy`。其餘 task LR、gain count、batch size、epochs、warmup 與 recovery 設定保持腳本原值。既有輸出不覆寫。已經執行中的 Python 不會熱載入修改；GPU 2 的舊輪次仍持有 RAM-only trajectory，這次未中斷或重啟。

稽核目前 ARC-C run：1565 步中最佳 greedy exact-match 為第 100 步的 72.0137%，最後 fitting evaluation 為 71.4164%；這些結果都在壓縮前。每個投影只有 32 個 trainable gains，192 個投影合計 6144 個 scalar。這是受限制的原生方向調整，不等同於普通 rank-32 LoRA 的參數自由度。1172 筆 eval 的 prompt 最長 190 tokens，沒有超過含 BOS 的 200-token 上限；字母／數字答案別名也沒有查到可解釋錯分的案例。沒有初始模型 accuracy 或已保存的 gain 分佈，因此不能把低分唯一歸因於某一原因。

本次改進保留原生 DEU、固定 gain 預算與純 scaling recovery，不新增自由 A/B：

- **任務梯度選擇**：用 training-derived guide 計算所有原生 DEU gain 的導數 `g_i = sigma_i * sum((X V_i) * (dL/dY U_i))`，不建立 dense weight gradient。兩個交錯視圖的平均導數乘積取正值，再除以梯度 RMS，兼顧跨視圖一致性與任務訊號幅度。選擇 top-r gains，而非直接認定高 activation energy 就最有利於任務。這是有限樣本估計，尚未證明大型 benchmark 改善。
- **FP32 master**：gain 參數及 singular values 保持 FP32，即使外層 `.to(bfloat16)` 也不再先把已學 gain 捨入。backbone、U/V、activation 與部署 factors 仍是 BF16。`1+gain`、係數乘法與 dense export merge 先以 FP32 算，再轉成部署 dtype。這降低 master／中間運算的量化問題；不保證獨立 residual forward 與 BF16 dense-merge forward 逐 bit 相同。
- **有限且多樣的候選篩選**：對原生 DEU 用一階加 diagonal empirical-Fisher 二階 deletion proxy；K cache 使用 discarded coordinate energy。各家族（QK、VO、Up–Down、K cache）分開排序並輪流取樣，避免把不同單位的 proxy 硬比。每輪最多 `2 * stripv3_candidates` 個候選做真正 guide evaluation；預設 candidates=4 即最多 8 個。proxy 只排序，原來的 paired recovery、search NLL、retention、audit 與實際儲存節省要求保留。這不保證找到 exhaustive search 的全域最佳候選。
- **分析式 byte count**：以部署矩陣形狀、bias、K basis 與 shared V cache 計算與 exported state 相同的 bytes，不再為了算記憶體而反覆重建全部 dense matrices。tiny model 已對照實際 deployed state。
- **日誌**：不再輸出 module 名稱、DEU indices 或 scaling index 清單。保留訓練 NLL／梯度範數／LR、accuracy、每輪候選摘要、NLL damage、全域 cost ratio 與 audit。SVD 進度只顯示 projection 計數。必要的 model export 結構仍由 checkpoint 格式保存；prediction-only 不寫模型或 trajectory。

另修正 shared latent V 的 guidance hook：V 壓縮後會繞過 `v_proj.forward`，現在可從 attention input 取得統計，並在 task-gradient probe 期間暫用完整 V projection，結束後恢復。這避免接受 V 壓縮後的空統計錯誤。

原有 baseline 可明確指定 `--stripv3_gain_selection activation --stripv3_screening exhaustive`。新方法的用法如下；先處理目前占用 GPU 2 的舊程序，再啟動，避免重疊：

```bash
bash cmd/stripv3_reasoning/gpu2_predictions.sh
```

測試命令（CPU，避免干擾目前 GPU 實驗）：

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /dataspace/P78123011/miniconda3/envs/py31014/bin/python \
  -m unittest discover -s tests -p 'test_stripv3*.py' -v
```

12 項測試涵蓋既有 Llama／Qwen2／Mistral cache、export、rollback，以及新增的 FP32 master、完整原生 gain 梯度 oracle、精簡日誌、byte count、shared-V 統計、候選上限與 optimized prediction-only 整合。這些是正確性驗證，還沒有新版 8B 準確率或端到端速度結果。

目前 prediction-only 策略仍依多次 eval 的最高分保存預測，且最佳 fitting predictions 不一定來自最後的壓縮模型。此既有策略本次未改；論文比較需要內部 validation 選模型、獨立 final evaluation，並分開回報未壓縮與壓縮後的分數。不要把反覆查詢 eval 的 best score 當成一次性 final test 結果。

## STRIPv3（DEU scaling 改進版）

`run_reasoning.py`、`run_code.py`、`run_generation.py` 支援 `--mode stripv3`，預設 BF16，預設處理所有 block 的 **Q/K/V/O/Up/Down**。

- 只訓練選定原生 DEU 的 scaling，不再使用自由的 LoRA A/B 補償。
- QK、VO、Up–Down 共同評估單邊／雙邊刪除，匯出時實際移除方向並吸收 scaling。
- `--stripv3_stage kv_cache` 為新版預設：共同搜尋權重壓縮與 RoPE 後 K 壓縮；V cache 直接存共享低維 detector 座標。
- `--stripv3_stage backbone` 僅做六種 projection 的權重壓縮。
- `--stripv3_scale_rank 16` 指定每個矩陣的可訓練 gain 數量，與最終保留 rank 不同。

新版 schema 為 `stripv3-scaling-v2`，不相容舊 free-A/B `stripv3-v1` 匯出；請重新訓練。KV 使用 eager reference attention，不宣稱加速。詳見 [方法規格](../../version_record/ver3.md) 與 [操作指南](../../version_record/STRIPv3.md)。

## Automatic Markdown experiment summaries

All `cmd/*/run.sh` batch entry points update one Markdown report after each dataset
invocation. The completed batch report is saved as
`outputs/summaries/<VERSION-or-suite>_<timestamp>_<pid>.md`. It lists dataset,
version, model, adapter mode, stage, rank, seed, process status, best recorded
metrics, and output links. Each seed/rank invocation receives its own row.

Scores come only from evaluation logs and supported result JSON artifacts changed
by that invocation. Each metric is maximized independently in its original units;
metrics in one row may therefore come from different evaluations. Unsupported or
absent scores are displayed as `No metric`. Generation runners that only write
predictions need a scoring stage before numerical scores can appear. Failed runs
are reported with their exit code; the scripts retain their existing stop-on-error
behavior. A report after interruption contains only invocations already recorded.

Use `SUMMARY_MD=/path/to/results.md` to choose the report location. Batch records
are kept in `logs/summaries/` for traceability. Run different concurrent batches
with different report paths. The wrapper inherits the runner's GPU environment,
does not change checkpoint policy, and leaves terminal progress output on the
terminal. Direct Python runner invocations bypass this batch reporting hook.

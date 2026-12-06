# NaNA reproduction on Qwen3-14B

本實驗依據 Min Xue 與 Artur Andrzejak 的 *SVD as a Fast Interpretability Method for Transformers* 及作者的 Native Network Anatomy 程式，將核心子空間分析與因果干預流程移植至使用者指定的 `Qwen/Qwen3-14B`。

[官方論文](https://proceedings.mlr.press/v306/xue26a.html) · [官方程式](https://github.com/minxue29031/NaNA)

## 程式與環境

- `upstream/` 保留官方程式，版本為 `d2d0b7b106a68fa030b99e6c2bc47683e191c950`。
- `nana_qwen.py` 實作 Qwen3 down projection 的 SVD、貢獻分數及最後一個位置的干預。
- `reproduce.py` 執行完整資料、統計、圖表與報告流程，已完成的 case 可以接續。
- `test_reproduction.py` 檢查 SwiGLU、未綁定的輸出權重、完整秩重建、干預位置與實際結果輸出。
- `run_qwen3_14b.sh` 使用現有 `py31014` 環境，下載固定版本的模型並固定在實體 GPU0 執行。

模型權重固定在 revision `40c069824f4251a91eefaf281ebe4c544efd3e18`，下載至 `/workspace/P78123011/cache`。模型 forward 使用 BF16，SVD、子空間分數與干預內積使用 FP32。環境版本記錄於 `requirements.txt` 及各次實驗的 `metadata.json`。

## 數學與 Qwen3 的處理

Qwen3 的 MLP 使用

$$
z=\operatorname{SiLU}(W_gx)\odot(W_ux),\qquad y=W_dz.
$$

程式從實際 `down_proj` 輸入擷取 $z$，將 down projection 分解為

$$
W_d=U\operatorname{diag}(s)V^T=\sum_i s_i u_i v_i^T.
$$

對目標 token $t$，取實際 `lm_head.weight[t]` 為方向 $e_t$，定義

$$
c_i=s_i(v_i^Tz)(u_i^Te_t),\qquad \sum_i c_i=e_t^TW_dz.
$$

Qwen3 的輸入 embedding 與輸出 lm_head 分別儲存，所以目標方向必須從輸出 lm_head 取得。gate、up、RMSNorm、attention 及 residual connection 皆正常執行。SVD 每層先完成一次，後續共用這些固定因子。

SCA 從原始 forward 的 $c_i$ 中選出最大的正值分量。固定選出的索引後，每次干預會重新執行完整模型，使用當下實際的 $z$。

$$
y_{\mathrm{keep}}=\sum_{i\in S_k}s_i u_i(v_i^Tz),\qquad
y_{\mathrm{ablate}}=y-y_{\mathrm{keep}},\qquad
y_{\mathrm{scale}}=y+\alpha s_j u_j(v_j^Tz).
$$

只有 prompt 最後一個位置的 down output 受到修改。每次 forward 結束即移除 hook。全部權重保持凍結，結果中會保存各層分解重建的誤差。

## 預設實驗

| 實驗資料 | 數量 | 來源與處理 |
|---|---:|---|
| Target variance | 100 | 官方固定 prompt、不同正向形容詞 |
| Prefix variance | 100 | 官方不同 prompt、固定 happy |
| Generalization | 100 | 官方 GPT2-Medium 的 prefixes，重新取得 Qwen3-14B 原始 top-1 token 作為目標 |
| Anchor cases | 20 | 論文 Appendix H 的 20 個案例 |

文字目標依官方實作評估單獨編碼後的第一個 token。Qwen tokenizer 可能將一個目標詞拆成多個 token，因此輸出會保留完整 tokenization 與 multi-token 標記。Generalization 直接使用 Qwen 的原始預測 ID。所有輸入使用原始 completion prompt。

Qwen3-14B 有 40 層。預設將原文 GPT2-Medium 的起點 7/24 按比例映射為 12/40，對零起算的第 12–39 層同時做 pathway intervention，全部 40 層都計算 SVD。

- 每層保留分量數為 `1, 2, 5, 10, 20, 50, 100`。
- 每個數量都執行重建及消融。
- 方法包含 SCA、只看 signed detector 的選擇、固定 seed 的全基底隨機選擇，以及原始 SwiGLU 神經元的正向目標貢獻選擇。
- 每個 anchor 另選 SCA 貢獻最高的單一 layer/component，測試 `alpha = -8, -4, -1, 0, 1, 4, 8`，並保存該層 down output 的直接 logit-lens 投影與最終預測。
- 指標包含目標 token probability、rank、top-1 accuracy、前 15 個預測 token、執行時間及 GPU 記憶體。
- 每層前 12 個奇異方向輸出正負兩側的 vocabulary projection，供語意檢視。

k 值、層數比例映射與單一 random seed 都是本次移植的明確設定。原始神經元基準依 target-directed contribution 排序。論文 Figure 7 的部分方法以跨樣本活動頻率選擇，應分別解讀。

## 啟動與接續

```bash
tmux new-session -d -s nana_qwen3_14b_gpu0 \
  'bash /workspace/P78123011/MediaTek_2026_LoRA/reference/NaNA_reproduce/run_qwen3_14b.sh'
tmux attach -t nana_qwen3_14b_gpu0
```

每次啟動會建立新的結果目錄。如需接續已中斷的同一次實驗，指定相同的 `NANA_RUN_ID`，並保留原始參數與程式版本。

```bash
NANA_RUN_ID=qwen3_14b_bf16_YYYYMMDD_HHMMSS bash run_qwen3_14b.sh
```

程式會檢查 resume 設定與程式 hash，重用已完成的逐層 SVD 及 case。每個 case 完成後原子寫入，避免將未完成檔案視為完成。

## 結果位置

`results/latest` 連結至最近啟動的模型結果目錄，包含以下資料。

| 路徑 | 內容 |
|---|---|
| `console.log`、`run.log` | 精簡進度與錯誤 |
| `metadata.json`、`dataset.json` | 模型版本、完整設定、程式 hash 與輸入資料 |
| `cases/*.json` | 每筆資料的目標、子空間選擇、預測分布與全部干預指標 |
| `metrics.csv`、`summary.csv` | 個別與彙整指標，機率另記跨樣本標準誤 |
| `svd_timing.csv`、`singular_values.json` | 分解時間、cache 狀態、誤差與完整奇異值 |
| `effector_tokens.json` | 正負奇異方向對應的高分 token |
| `figures/*.png` | 重建與消融曲線、奇異值頻譜、active-subspace 熱圖 |
| `full_rank_control.json` | 完整秩重建相對於 BF16 原模型的最終 logit 差異與 top-1 檢查 |
| `resources.json` | 整體時間與 peak allocated/reserved GPU memory |
| `report.md` | 自動產生的結果報告，執行中每 10 筆更新 |
| `status.json` | 已完成案例數及完成狀態 |

SVD 因子保存在 `svd_cache/Qwen--Qwen3-14B/<revision>/`。40 層 FP32 因子約占 18 GB，執行時與 BF16 模型共同駐留 GPU。SVD 計時含新因子的序列化或既有 cache 的讀取。干預 forward 計時包含分析 hook 的成本。

## 論文結果的對應範圍

本次復現的範圍包含 NaNA 核心 down-projection 解剖、方向 token 解讀、20 案例、受控資料、generalization、重建、消融、單方向干預、random/neuronal 比較與資源統計。Qwen3-14B 是依使用者指定新增的模型，數字需由本次實測取得。

論文提供的 GPT-2 SAE 與 TransCoder checkpoint 尺寸與架構不適用於 Qwen3-14B，本次結果未包含這兩項預訓練基準。自動語意評分需外部評審模型，這裡先輸出原始 token 清單。up-projection detector 的語意標記涉及 SwiGLU 乘法 gate，需要另行定義，本次實驗分析實際 down projection。

局部線性分解滿足上面的加總恆等式。最終預測還經過下游正規化與非線性，因此保留少量正向分量能否重現預測，需要從實際重建曲線判斷。

## 相鄰層 DEU 剪枝

`deu_pruning.py` 在固定 Qwen3-4B、8B、14B checkpoint 的 SVD 基底上，對所有相鄰的
MLP down projection 做單一 DEU 消融。每對相鄰層預設抽取 32 個前層 DEU，依奇異值排序
區間與校準資料的 detector 能量分層抽樣。每次只消融一個前層 DEU，留存所有後層 DEU
對固定目標 token 的原始分數和差值。兩個 prompt 各占主謂一致性對照的一側，同一組不會
跨校準與測試集。這是 16 筆校準、8 筆測試的 pilot。

逐層四格比較使用從校準集找到的正向、負向、最大絕對變化，以及同前層 DEU、
同後層 rank 區間的隨機候選。另在固定 12 個候選中比較三種剪除 4 個 DEU 的策略，
包含窮舉全部 495 個選擇。窮舉最優性限於這個候選池、rank 預算和校準目標。

```bash
tmux new-session -d -s nana_deu_pruning_gpu1 'bash run_deu_pruning_gpu1.sh'
```

執行器依 `nvidia-smi` 的實體 GPU 1 UUID 綁定 CUDA。可用 `NANA_RUN_ID` 指定輸出
子目錄，`NANA_PYTHON` 和 `NANA_CACHE` 指定 Python 與模型 cache。產物位於已忽略的
`results/deu_pruning/`，各模型的 `metadata.json` 說明原始陣列的軸與索引。

| 產物 | 內容 |
|---|---|
| `report.md` | 三模型策略測試表及圖表入口 |
| `layers_XX_YY.npz` | 未剪與剪後的 detector、effector、signed DEU 分數、差值和最終輸出指標 |
| `four_cells_XX_YY.npz` | 候選與對照的四種 mask、每個 prompt 的原始量測及兩種干預範圍 |
| `interactions.csv` | 逐層、逐候選的平均分數變化及四格交互值 |
| `search_metrics.npz`、`search.json` | 搜尋中評估過的 mask、校準原始指標、所選方法的測試原始指標及摘要 |
| `cases.json`、`baseline_logits.npy` | prompt、目標和干擾 token、資料分割和原模型的最終位置 logits |
| `overview.png`、`signed_changes.png`、`strategy.png` | 逐層摘要、帶正負號的變化熱圖和策略比較 |

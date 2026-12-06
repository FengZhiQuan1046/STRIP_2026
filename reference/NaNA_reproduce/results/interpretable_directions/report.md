# Qwen3 的 NaNA interpretable directions

本次比較官方 Qwen3-14B、8B 和 4B。原請求的 13B 以專案既有的官方 14B checkpoint 代替。
[Qwen3 官方模型列表](https://huggingface.co/collections/Qwen/qwen3)

沿用專案的做法，對每層 MLP down projection 做 FP32 SVD，將 DEU 的 effector 向量 \(u\) 和 \(-u\) 分別經 LM head 投影，各取分數最高的 20 個 token。以 GPT-4o-mini 評定每側 token 的語意一致性，只有 High 算作可解釋。[NaNA 論文](https://proceedings.mlr.press/v306/xue26a.html)

帶符號佔比以兩側共計的方向數為分母。DEU 佔比以奇異分量數為分母，每個分量任一側為 High 即計一次。正負符號取決於 SVD 所選的基底。表中的佔比在該模型全數評分後填入。

| 模型 | 已匯出層數 | 已評方向 / 總方向 | High 正向 | High 負向 | 帶符號佔比 | DEU 佔比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-14B | 40/40 | 167,677 / 409,600 | 27 | 66 | 評分中 | 評分中 |
| Qwen3-8B | 36/36 | 0 / 294,912 | 0 | 0 | 評分中 | 評分中 |
| Qwen3-4B | 36/36 | 0 / 184,320 | 0 | 0 | 評分中 | 評分中 |

## 資料檔

- [Qwen3-14B 正負向 DEU token JSON 索引](Qwen3-14B/deu_tokens/index.json)
- [Qwen3-8B 正負向 DEU token JSON 索引](Qwen3-8B/deu_tokens/index.json)
- [Qwen3-4B 正負向 DEU token JSON 索引](Qwen3-4B/deu_tokens/index.json)

各層 JSON 依正負側分組，保留分量編號、奇異值及依投影分數排序的 token、ID 和分數。負側分數依 \(-u\) 計算。語意評分與概念標籤保存在各模型的 `judgments.jsonl`，可用層、分量編號及方向合併。

[逐層統計 CSV](interpretability_summary.csv)

評分程序已停止，錯誤原因為 `OpenAI HTTP 520; check API credentials/billing`。

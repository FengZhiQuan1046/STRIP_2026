# Model size and published GLUE results

| Model | Parameters | FP16/BF16 weights¹ | Adaptation | CoLA | SST-2 | MRPC | STS-B | QQP | MNLI | QNLI | RTE |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeBERTa-v3-base | ≈184M | ≈368 MB | Task-specific LoRA, rank 16 | 69.9 | 95.1 | 89.9 / 93.6 | 91.7 / 91.1 | 92.0 / 89.4 | 90.4 / 90.5 | 94.6 | 85.1 |
| Llama-2-7B | ≈7B | ≈14 GB | Task-specific LoRA, rank 6 | 61.63 | 75.74 | 68.00 | — | 75.83 | 77.46 | 77.25 | 52.22 |

¹ Weight-only estimates use two bytes per parameter. DeBERTa's total includes 86M backbone and 98M embedding parameters. [Microsoft model card](https://huggingface.co/microsoft/deberta-v3-base), [Meta model card](https://huggingface.co/meta-llama/Llama-2-7b-hf)

Scores use a 0–100 scale. DeBERTa values are the LoftQ rank-16 LoRA development-set baseline, reported as the median over four seeds. Paired values are MRPC/QQP accuracy and F1, STS-B Pearson and Spearman, and MNLI matched and mismatched accuracy. [LoftQ, Tables 1–2](https://proceedings.iclr.cc/paper_files/paper/2024/file/39ec972afab01e0d8ddc6834a9d12ac1-Paper-Conference.pdf#page=6)

Llama values reproduce the Task LoRA row in LoRA-LEGO. Its table does not specify a separate metric for each task. The dash indicates an unreported value. Both rows use task-specific LoRA. DeBERTa uses rank 16 and Llama uses rank 6. Their training and evaluation protocols differ. [LoRA-LEGO, Table 3](https://proceedings.iclr.cc/paper_files/paper/2025/file/b54e0146a82945f01e69c2e3309ba925-Paper-Conference.pdf#page=8)

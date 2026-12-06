# NaNA interpretable directions in Qwen3

This run compares the official Qwen3-14B, 8B, and 4B checkpoints. The requested 13B slot uses the project’s existing official 14B checkpoint.
[Official Qwen3 models](https://huggingface.co/collections/Qwen/qwen3)

Each MLP down projection is decomposed with FP32 SVD. Both signs of each DEU effector vector are projected through the LM head, and the 20 highest-scoring tokens per sign are retained. GPT-4o-mini rates semantic coherence per sign. Only High counts as interpretable.
[NaNA paper](https://proceedings.mlr.press/v306/xue26a.html)

The signed fraction uses both signs as individual directions. The DEU fraction counts a singular component once when either sign is rated High. Signs depend on the SVD basis. Fractions are shown once all directions in a model have been rated.

| Model | Exported layers | Rated / total directions | Positive High | Negative High | Signed fraction | DEU fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-14B | 40/40 | 167,677 / 409,600 | 27 | 66 | Incomplete | Incomplete |
| Qwen3-8B | 36/36 | 0 / 294,912 | 0 | 0 | Incomplete | Incomplete |
| Qwen3-4B | 36/36 | 0 / 184,320 | 0 | 0 | Incomplete | Incomplete |

## Data files

- [Qwen3-14B positive and negative DEU token JSON index](Qwen3-14B/deu_tokens/index.json)
- [Qwen3-8B positive and negative DEU token JSON index](Qwen3-8B/deu_tokens/index.json)
- [Qwen3-4B positive and negative DEU token JSON index](Qwen3-4B/deu_tokens/index.json)

Layer JSONs group tokens by sign and retain component IDs, singular values, token IDs, token strings, and projection scores. Negative-side scores use the negated direction. Ratings and concept labels are in each model’s `judgments.jsonl` and can be joined by layer, component, and sign.

[Layerwise statistics (CSV)](interpretability_summary.csv)

Rating stopped with error `OpenAI HTTP 520; check API credentials/billing`.

# Qwen3 adjacent-layer DEU pruning

For each pair of adjacent MLP down projections, upstream DEUs are sampled in strata based on singular-value rank and calibration activation energy. Each intervention removes one rank-one DEU contribution and records the before and after scores of all downstream DEUs for each prompt. The score is `σⱼ(vⱼᵀz)(uⱼᵀeₜ)`. A positive change means a larger direct contribution to the fixed target token.

The layer sweep intervenes on the last prompt position. The four-condition analysis tests last-position and all-position interventions separately. The interaction is the margin cost of removing the downstream DEU with upstream pruning minus that cost with the upstream DEU retained. A positive value means downstream removal becomes more costly after upstream removal.

The search removes four of 12 calibration-selected DEUs and compares one-shot ranking, recomputed greedy selection, and exhaustive search over 495 masks. Masks are selected using calibration KL and evaluated on independent held-out prompts. This subject–verb agreement pilot splits prompts by contrast group.

| Model | Method | Calibration KL ↓ | Held-out KL ↓ | Held-out margin ↑ | Held-out accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | full | 0 | 0.00144394 | 3.8438 | 100.0% |
| Qwen3-4B | one_shot | 0.00135865 | 0.00295353 | 3.8359 | 100.0% |
| Qwen3-4B | recomputed_greedy | 0.00120442 | 0.00294054 | 3.8711 | 100.0% |
| Qwen3-4B | exhaustive | 0.00120442 | 0.00294054 | 3.8711 | 100.0% |
| Qwen3-8B | In progress | — | — | — | — |
| Qwen3-14B | In progress | — | — | — | — |

## Qwen3-4B

[Layerwise changes and four-condition interactions](Qwen3-4B/overview.png) · [Signed score-change heatmap](Qwen3-4B/signed_changes.png) · [Pruning strategy comparison](Qwen3-4B/strategy.png)

![Qwen3-4B Pruning strategies](Qwen3-4B/strategy.png)

[Layerwise candidates and controls (CSV)](Qwen3-4B/interactions.csv) · [Masks and comparison metrics](Qwen3-4B/search.json) · [Raw data schema](Qwen3-4B/metadata.json)

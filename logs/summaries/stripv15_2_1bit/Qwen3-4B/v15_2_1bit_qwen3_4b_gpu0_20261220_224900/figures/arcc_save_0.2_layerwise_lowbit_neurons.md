# V15.2 1-bit layerwise MLP neuron allocation

Run: `v15_2_1bit_qwen3_4b_gpu0_20261220_224900`
Scope: ARC-C. Target whole-model storage saving: 20%; actual saving: 20.013047%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. The orange curve shows recorded initialization in the same panel as the final-count bars.

![Recorded final low-bit neuron counts](arcc_save_0.2_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 | 6228 | 6292 | 3436 | 64.68% | 64 |
| 1 | 4183 | 4183 | 5545 | 43.00% | 0 |
| 2 | 4746 | 4746 | 4982 | 48.79% | 0 |
| 3 | 4187 | 4251 | 5477 | 43.70% | 64 |
| 4 | 1545 | 1545 | 8183 | 15.88% | 0 |
| 5 | 127 | 127 | 9601 | 1.31% | 0 |
| 6 | 0 | 0 | 9728 | 0.00% | 0 |
| 7 | 0 | 0 | 9728 | 0.00% | 0 |
| 8 | 11 | 11 | 9717 | 0.11% | 0 |
| 9 | 6 | 6 | 9722 | 0.06% | 0 |
| 10 | 5 | 5 | 9723 | 0.05% | 0 |
| 11 | 14 | 14 | 9714 | 0.14% | 0 |
| 12 | 25 | 25 | 9703 | 0.26% | 0 |
| 13 | 41 | 41 | 9687 | 0.42% | 0 |
| 14 | 71 | 71 | 9657 | 0.73% | 0 |
| 15 | 203 | 203 | 9525 | 2.09% | 0 |
| 16 | 279 | 279 | 9449 | 2.87% | 0 |
| 17 | 771 | 771 | 8957 | 7.93% | 0 |
| 18 | 1314 | 1314 | 8414 | 13.51% | 0 |
| 19 | 1966 | 1966 | 7762 | 20.21% | 0 |
| 20 | 2550 | 2550 | 7178 | 26.21% | 0 |
| 21 | 3362 | 3362 | 6366 | 34.56% | 0 |
| 22 | 3400 | 3400 | 6328 | 34.95% | 0 |
| 23 | 4026 | 4026 | 5702 | 41.39% | 0 |
| 24 | 4525 | 4525 | 5203 | 46.52% | 0 |
| 25 | 4797 | 4797 | 4931 | 49.31% | 0 |
| 26 | 5162 | 5162 | 4566 | 53.06% | 0 |
| 27 | 5477 | 5477 | 4251 | 56.30% | 0 |
| 28 | 5703 | 5767 | 3961 | 59.28% | 64 |
| 29 | 6434 | 6434 | 3294 | 66.14% | 0 |
| 30 | 6854 | 6854 | 2874 | 70.46% | 0 |
| 31 | 7199 | 7199 | 2529 | 74.00% | 0 |
| 32 | 7397 | 7397 | 2331 | 76.04% | 0 |
| 33 | 7495 | 7495 | 2233 | 77.05% | 0 |
| 34 | 7869 | 7869 | 1859 | 80.89% | 0 |
| 35 | 7768 | 7576 | 2152 | 77.88% | -192 |

[CSV data](arcc_save_0.2_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.2_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15_2_1bit/Qwen3-4B/arcc/save_0.2/v15_2_1bit_qwen3_4b_gpu0_20261220_224900_arcc_save_0.2/compression.json`.

# V15.1 1-bit layerwise MLP neuron allocation

Run: `v15_1_1bit_qwen3_4b_gpu1_20261220_152510`
Scope: ARC-C. Target whole-model storage saving: 50%; actual saving: 50.013568%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. Initial allocations were not saved separately, so initial counts and differences are unavailable.

![Recorded final low-bit neuron counts](arcc_save_0.5_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 |  | 8033 | 1695 | 82.58% |  |
| 1 |  | 8033 | 1695 | 82.58% |  |
| 2 |  | 8032 | 1696 | 82.57% |  |
| 3 |  | 8033 | 1695 | 82.58% |  |
| 4 |  | 8032 | 1696 | 82.57% |  |
| 5 |  | 8033 | 1695 | 82.58% |  |
| 6 |  | 8032 | 1696 | 82.57% |  |
| 7 |  | 8032 | 1696 | 82.57% |  |
| 8 |  | 8031 | 1697 | 82.56% |  |
| 9 |  | 8032 | 1696 | 82.57% |  |
| 10 |  | 8033 | 1695 | 82.58% |  |
| 11 |  | 8031 | 1697 | 82.56% |  |
| 12 |  | 8034 | 1694 | 82.59% |  |
| 13 |  | 8033 | 1695 | 82.58% |  |
| 14 |  | 8031 | 1697 | 82.56% |  |
| 15 |  | 8033 | 1695 | 82.58% |  |
| 16 |  | 8034 | 1694 | 82.59% |  |
| 17 |  | 8032 | 1696 | 82.57% |  |
| 18 |  | 8032 | 1696 | 82.57% |  |
| 19 |  | 8031 | 1697 | 82.56% |  |
| 20 |  | 8033 | 1695 | 82.58% |  |
| 21 |  | 8034 | 1694 | 82.59% |  |
| 22 |  | 8033 | 1695 | 82.58% |  |
| 23 |  | 8033 | 1695 | 82.58% |  |
| 24 |  | 8031 | 1697 | 82.56% |  |
| 25 |  | 8032 | 1696 | 82.57% |  |
| 26 |  | 8032 | 1696 | 82.57% |  |
| 27 |  | 8034 | 1694 | 82.59% |  |
| 28 |  | 8033 | 1695 | 82.58% |  |
| 29 |  | 8031 | 1697 | 82.56% |  |
| 30 |  | 8034 | 1694 | 82.59% |  |
| 31 |  | 8031 | 1697 | 82.56% |  |
| 32 |  | 8033 | 1695 | 82.58% |  |
| 33 |  | 8031 | 1697 | 82.56% |  |
| 34 |  | 8032 | 1696 | 82.57% |  |
| 35 |  | 8037 | 1691 | 82.62% |  |

[CSV data](arcc_save_0.5_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.5_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15_1_1bit/Qwen3-4B/arcc/save_0.5/v15_1_1bit_qwen3_4b_gpu1_20261220_152510_arcc_save_0.5/compression.json`.

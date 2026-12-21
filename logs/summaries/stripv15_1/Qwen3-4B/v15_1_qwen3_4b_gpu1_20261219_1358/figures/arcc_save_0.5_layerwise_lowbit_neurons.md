# V15.1 2-bit layerwise MLP neuron allocation

Run: `v15_1_qwen3_4b_gpu1_20261219_1358`
Scope: ARC-C. Target whole-model storage saving: 50%; actual saving: 50.013248%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. Initial allocations were not saved separately, so initial counts and differences are unavailable.

![Recorded final low-bit neuron counts](arcc_save_0.5_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 |  | 8628 | 1100 | 88.69% |  |
| 1 |  | 8627 | 1101 | 88.68% |  |
| 2 |  | 8626 | 1102 | 88.67% |  |
| 3 |  | 8627 | 1101 | 88.68% |  |
| 4 |  | 8627 | 1101 | 88.68% |  |
| 5 |  | 8627 | 1101 | 88.68% |  |
| 6 |  | 8626 | 1102 | 88.67% |  |
| 7 |  | 8628 | 1100 | 88.69% |  |
| 8 |  | 8628 | 1100 | 88.69% |  |
| 9 |  | 8626 | 1102 | 88.67% |  |
| 10 |  | 8627 | 1101 | 88.68% |  |
| 11 |  | 8627 | 1101 | 88.68% |  |
| 12 |  | 8628 | 1100 | 88.69% |  |
| 13 |  | 8626 | 1102 | 88.67% |  |
| 14 |  | 8628 | 1100 | 88.69% |  |
| 15 |  | 8628 | 1100 | 88.69% |  |
| 16 |  | 8628 | 1100 | 88.69% |  |
| 17 |  | 8628 | 1100 | 88.69% |  |
| 18 |  | 8626 | 1102 | 88.67% |  |
| 19 |  | 8627 | 1101 | 88.68% |  |
| 20 |  | 8627 | 1101 | 88.68% |  |
| 21 |  | 8627 | 1101 | 88.68% |  |
| 22 |  | 8628 | 1100 | 88.69% |  |
| 23 |  | 8628 | 1100 | 88.69% |  |
| 24 |  | 8628 | 1100 | 88.69% |  |
| 25 |  | 8626 | 1102 | 88.67% |  |
| 26 |  | 8628 | 1100 | 88.69% |  |
| 27 |  | 8627 | 1101 | 88.68% |  |
| 28 |  | 8628 | 1100 | 88.69% |  |
| 29 |  | 8628 | 1100 | 88.69% |  |
| 30 |  | 8628 | 1100 | 88.69% |  |
| 31 |  | 8627 | 1101 | 88.68% |  |
| 32 |  | 8628 | 1100 | 88.69% |  |
| 33 |  | 8627 | 1101 | 88.68% |  |
| 34 |  | 8626 | 1102 | 88.67% |  |
| 35 |  | 8628 | 1100 | 88.69% |  |

[CSV data](arcc_save_0.5_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.5_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15_1/Qwen3-4B/arcc/save_0.5/v15_1_qwen3_4b_gpu1_20261219_1358_arcc_save_0.5/compression.json`.

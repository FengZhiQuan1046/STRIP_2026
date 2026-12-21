# V15.1 2-bit layerwise MLP neuron allocation

Run: `v15_1_qwen3_4b_gpu1_20261219_1358`
Scope: ARC-C. Target whole-model storage saving: 20%; actual saving: 20.013541%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. Initial allocations were not saved separately, so initial counts and differences are unavailable.

![Recorded final low-bit neuron counts](arcc_save_0.2_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 |  | 3452 | 6276 | 35.49% |  |
| 1 |  | 3453 | 6275 | 35.50% |  |
| 2 |  | 3452 | 6276 | 35.49% |  |
| 3 |  | 3452 | 6276 | 35.49% |  |
| 4 |  | 3451 | 6277 | 35.47% |  |
| 5 |  | 3453 | 6275 | 35.50% |  |
| 6 |  | 3451 | 6277 | 35.47% |  |
| 7 |  | 3452 | 6276 | 35.49% |  |
| 8 |  | 3453 | 6275 | 35.50% |  |
| 9 |  | 3453 | 6275 | 35.50% |  |
| 10 |  | 3451 | 6277 | 35.47% |  |
| 11 |  | 3451 | 6277 | 35.47% |  |
| 12 |  | 3453 | 6275 | 35.50% |  |
| 13 |  | 3453 | 6275 | 35.50% |  |
| 14 |  | 3451 | 6277 | 35.47% |  |
| 15 |  | 3453 | 6275 | 35.50% |  |
| 16 |  | 3453 | 6275 | 35.50% |  |
| 17 |  | 3453 | 6275 | 35.50% |  |
| 18 |  | 3451 | 6277 | 35.47% |  |
| 19 |  | 3451 | 6277 | 35.47% |  |
| 20 |  | 3452 | 6276 | 35.49% |  |
| 21 |  | 3451 | 6277 | 35.47% |  |
| 22 |  | 3451 | 6277 | 35.47% |  |
| 23 |  | 3453 | 6275 | 35.50% |  |
| 24 |  | 3451 | 6277 | 35.47% |  |
| 25 |  | 3452 | 6276 | 35.49% |  |
| 26 |  | 3452 | 6276 | 35.49% |  |
| 27 |  | 3454 | 6274 | 35.51% |  |
| 28 |  | 3454 | 6274 | 35.51% |  |
| 29 |  | 3453 | 6275 | 35.50% |  |
| 30 |  | 3453 | 6275 | 35.50% |  |
| 31 |  | 3453 | 6275 | 35.50% |  |
| 32 |  | 3453 | 6275 | 35.50% |  |
| 33 |  | 3450 | 6278 | 35.46% |  |
| 34 |  | 3453 | 6275 | 35.50% |  |
| 35 |  | 3454 | 6274 | 35.51% |  |

[CSV data](arcc_save_0.2_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.2_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15_1/Qwen3-4B/arcc/save_0.2/v15_1_qwen3_4b_gpu1_20261219_1358_arcc_save_0.2/compression.json`.

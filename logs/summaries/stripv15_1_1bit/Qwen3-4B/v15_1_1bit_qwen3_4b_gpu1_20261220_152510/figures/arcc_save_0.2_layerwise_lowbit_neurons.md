# V15.1 1-bit layerwise MLP neuron allocation

Run: `v15_1_1bit_qwen3_4b_gpu1_20261220_152510`
Scope: ARC-C. Target whole-model storage saving: 20%; actual saving: 20.013392%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. Initial allocations were not saved separately, so initial counts and differences are unavailable.

![Recorded final low-bit neuron counts](arcc_save_0.2_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 |  | 3216 | 6512 | 33.06% |  |
| 1 |  | 3215 | 6513 | 33.05% |  |
| 2 |  | 3214 | 6514 | 33.04% |  |
| 3 |  | 3215 | 6513 | 33.05% |  |
| 4 |  | 3216 | 6512 | 33.06% |  |
| 5 |  | 3215 | 6513 | 33.05% |  |
| 6 |  | 3216 | 6512 | 33.06% |  |
| 7 |  | 3215 | 6513 | 33.05% |  |
| 8 |  | 3217 | 6511 | 33.07% |  |
| 9 |  | 3216 | 6512 | 33.06% |  |
| 10 |  | 3214 | 6514 | 33.04% |  |
| 11 |  | 3216 | 6512 | 33.06% |  |
| 12 |  | 3215 | 6513 | 33.05% |  |
| 13 |  | 3217 | 6511 | 33.07% |  |
| 14 |  | 3214 | 6514 | 33.04% |  |
| 15 |  | 3215 | 6513 | 33.05% |  |
| 16 |  | 3215 | 6513 | 33.05% |  |
| 17 |  | 3217 | 6511 | 33.07% |  |
| 18 |  | 3217 | 6511 | 33.07% |  |
| 19 |  | 3214 | 6514 | 33.04% |  |
| 20 |  | 3217 | 6511 | 33.07% |  |
| 21 |  | 3216 | 6512 | 33.06% |  |
| 22 |  | 3214 | 6514 | 33.04% |  |
| 23 |  | 3216 | 6512 | 33.06% |  |
| 24 |  | 3215 | 6513 | 33.05% |  |
| 25 |  | 3216 | 6512 | 33.06% |  |
| 26 |  | 3214 | 6514 | 33.04% |  |
| 27 |  | 3215 | 6513 | 33.05% |  |
| 28 |  | 3217 | 6511 | 33.07% |  |
| 29 |  | 3215 | 6513 | 33.05% |  |
| 30 |  | 3216 | 6512 | 33.06% |  |
| 31 |  | 3216 | 6512 | 33.06% |  |
| 32 |  | 3216 | 6512 | 33.06% |  |
| 33 |  | 3215 | 6513 | 33.05% |  |
| 34 |  | 3216 | 6512 | 33.06% |  |
| 35 |  | 3216 | 6512 | 33.06% |  |

[CSV data](arcc_save_0.2_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.2_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15_1_1bit/Qwen3-4B/arcc/save_0.2/v15_1_1bit_qwen3_4b_gpu1_20261220_152510_arcc_save_0.2/compression.json`.

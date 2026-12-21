# V15.1 1-bit layerwise MLP neuron allocation

Run: `v15_1_1bit_qwen3_4b_gpu1_20261220_152510`
Scope: ARC-C. Target whole-model storage saving: 40%; actual saving: 40.013510%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. Initial allocations were not saved separately, so initial counts and differences are unavailable.

![Recorded final low-bit neuron counts](arcc_save_0.4_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 |  | 6427 | 3301 | 66.07% |  |
| 1 |  | 6428 | 3300 | 66.08% |  |
| 2 |  | 6427 | 3301 | 66.07% |  |
| 3 |  | 6428 | 3300 | 66.08% |  |
| 4 |  | 6428 | 3300 | 66.08% |  |
| 5 |  | 6426 | 3302 | 66.06% |  |
| 6 |  | 6427 | 3301 | 66.07% |  |
| 7 |  | 6427 | 3301 | 66.07% |  |
| 8 |  | 6426 | 3302 | 66.06% |  |
| 9 |  | 6426 | 3302 | 66.06% |  |
| 10 |  | 6426 | 3302 | 66.06% |  |
| 11 |  | 6427 | 3301 | 66.07% |  |
| 12 |  | 6427 | 3301 | 66.07% |  |
| 13 |  | 6427 | 3301 | 66.07% |  |
| 14 |  | 6426 | 3302 | 66.06% |  |
| 15 |  | 6428 | 3300 | 66.08% |  |
| 16 |  | 6428 | 3300 | 66.08% |  |
| 17 |  | 6428 | 3300 | 66.08% |  |
| 18 |  | 6428 | 3300 | 66.08% |  |
| 19 |  | 6425 | 3303 | 66.05% |  |
| 20 |  | 6427 | 3301 | 66.07% |  |
| 21 |  | 6427 | 3301 | 66.07% |  |
| 22 |  | 6426 | 3302 | 66.06% |  |
| 23 |  | 6427 | 3301 | 66.07% |  |
| 24 |  | 6427 | 3301 | 66.07% |  |
| 25 |  | 6426 | 3302 | 66.06% |  |
| 26 |  | 6427 | 3301 | 66.07% |  |
| 27 |  | 6427 | 3301 | 66.07% |  |
| 28 |  | 6427 | 3301 | 66.07% |  |
| 29 |  | 6427 | 3301 | 66.07% |  |
| 30 |  | 6425 | 3303 | 66.05% |  |
| 31 |  | 6427 | 3301 | 66.07% |  |
| 32 |  | 6426 | 3302 | 66.06% |  |
| 33 |  | 6427 | 3301 | 66.07% |  |
| 34 |  | 6426 | 3302 | 66.06% |  |
| 35 |  | 6428 | 3300 | 66.08% |  |

[CSV data](arcc_save_0.4_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.4_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15_1_1bit/Qwen3-4B/arcc/save_0.4/v15_1_1bit_qwen3_4b_gpu1_20261220_152510_arcc_save_0.4/compression.json`.

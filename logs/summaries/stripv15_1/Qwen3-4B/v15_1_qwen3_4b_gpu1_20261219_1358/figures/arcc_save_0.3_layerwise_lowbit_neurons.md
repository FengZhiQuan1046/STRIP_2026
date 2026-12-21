# V15.1 2-bit layerwise MLP neuron allocation

Run: `v15_1_qwen3_4b_gpu1_20261219_1358`
Scope: ARC-C. Target whole-model storage saving: 30%; actual saving: 30.013215%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. Initial allocations were not saved separately, so initial counts and differences are unavailable.

![Recorded final low-bit neuron counts](arcc_save_0.3_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 |  | 5177 | 4551 | 53.22% |  |
| 1 |  | 5176 | 4552 | 53.21% |  |
| 2 |  | 5177 | 4551 | 53.22% |  |
| 3 |  | 5177 | 4551 | 53.22% |  |
| 4 |  | 5176 | 4552 | 53.21% |  |
| 5 |  | 5178 | 4550 | 53.23% |  |
| 6 |  | 5178 | 4550 | 53.23% |  |
| 7 |  | 5177 | 4551 | 53.22% |  |
| 8 |  | 5176 | 4552 | 53.21% |  |
| 9 |  | 5178 | 4550 | 53.23% |  |
| 10 |  | 5176 | 4552 | 53.21% |  |
| 11 |  | 5178 | 4550 | 53.23% |  |
| 12 |  | 5177 | 4551 | 53.22% |  |
| 13 |  | 5178 | 4550 | 53.23% |  |
| 14 |  | 5177 | 4551 | 53.22% |  |
| 15 |  | 5178 | 4550 | 53.23% |  |
| 16 |  | 5176 | 4552 | 53.21% |  |
| 17 |  | 5178 | 4550 | 53.23% |  |
| 18 |  | 5176 | 4552 | 53.21% |  |
| 19 |  | 5178 | 4550 | 53.23% |  |
| 20 |  | 5178 | 4550 | 53.23% |  |
| 21 |  | 5178 | 4550 | 53.23% |  |
| 22 |  | 5177 | 4551 | 53.22% |  |
| 23 |  | 5178 | 4550 | 53.23% |  |
| 24 |  | 5177 | 4551 | 53.22% |  |
| 25 |  | 5178 | 4550 | 53.23% |  |
| 26 |  | 5178 | 4550 | 53.23% |  |
| 27 |  | 5177 | 4551 | 53.22% |  |
| 28 |  | 5178 | 4550 | 53.23% |  |
| 29 |  | 5177 | 4551 | 53.22% |  |
| 30 |  | 5177 | 4551 | 53.22% |  |
| 31 |  | 5178 | 4550 | 53.23% |  |
| 32 |  | 5177 | 4551 | 53.22% |  |
| 33 |  | 5176 | 4552 | 53.21% |  |
| 34 |  | 5175 | 4553 | 53.20% |  |
| 35 |  | 5179 | 4549 | 53.24% |  |

[CSV data](arcc_save_0.3_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.3_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15_1/Qwen3-4B/arcc/save_0.3/v15_1_qwen3_4b_gpu1_20261219_1358_arcc_save_0.3/compression.json`.

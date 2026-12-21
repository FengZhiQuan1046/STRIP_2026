# V15.1 1-bit layerwise MLP neuron allocation

Run: `v15_1_1bit_qwen3_4b_gpu1_20261220_152510`
Scope: ARC-C. Target whole-model storage saving: 30%; actual saving: 30.013451%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. Initial allocations were not saved separately, so initial counts and differences are unavailable.

![Recorded final low-bit neuron counts](arcc_save_0.3_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 |  | 4820 | 4908 | 49.55% |  |
| 1 |  | 4822 | 4906 | 49.57% |  |
| 2 |  | 4821 | 4907 | 49.56% |  |
| 3 |  | 4821 | 4907 | 49.56% |  |
| 4 |  | 4821 | 4907 | 49.56% |  |
| 5 |  | 4820 | 4908 | 49.55% |  |
| 6 |  | 4821 | 4907 | 49.56% |  |
| 7 |  | 4822 | 4906 | 49.57% |  |
| 8 |  | 4822 | 4906 | 49.57% |  |
| 9 |  | 4820 | 4908 | 49.55% |  |
| 10 |  | 4820 | 4908 | 49.55% |  |
| 11 |  | 4821 | 4907 | 49.56% |  |
| 12 |  | 4820 | 4908 | 49.55% |  |
| 13 |  | 4821 | 4907 | 49.56% |  |
| 14 |  | 4820 | 4908 | 49.55% |  |
| 15 |  | 4821 | 4907 | 49.56% |  |
| 16 |  | 4822 | 4906 | 49.57% |  |
| 17 |  | 4822 | 4906 | 49.57% |  |
| 18 |  | 4820 | 4908 | 49.55% |  |
| 19 |  | 4822 | 4906 | 49.57% |  |
| 20 |  | 4820 | 4908 | 49.55% |  |
| 21 |  | 4821 | 4907 | 49.56% |  |
| 22 |  | 4820 | 4908 | 49.55% |  |
| 23 |  | 4823 | 4905 | 49.58% |  |
| 24 |  | 4822 | 4906 | 49.57% |  |
| 25 |  | 4820 | 4908 | 49.55% |  |
| 26 |  | 4821 | 4907 | 49.56% |  |
| 27 |  | 4822 | 4906 | 49.57% |  |
| 28 |  | 4821 | 4907 | 49.56% |  |
| 29 |  | 4823 | 4905 | 49.58% |  |
| 30 |  | 4820 | 4908 | 49.55% |  |
| 31 |  | 4823 | 4905 | 49.58% |  |
| 32 |  | 4821 | 4907 | 49.56% |  |
| 33 |  | 4821 | 4907 | 49.56% |  |
| 34 |  | 4822 | 4906 | 49.57% |  |
| 35 |  | 4824 | 4904 | 49.59% |  |

[CSV data](arcc_save_0.3_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.3_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15_1_1bit/Qwen3-4B/arcc/save_0.3/v15_1_1bit_qwen3_4b_gpu1_20261220_152510_arcc_save_0.3/compression.json`.

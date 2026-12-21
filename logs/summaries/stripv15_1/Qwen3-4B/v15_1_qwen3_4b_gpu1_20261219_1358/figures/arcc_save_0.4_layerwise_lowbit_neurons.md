# V15.1 2-bit layerwise MLP neuron allocation

Run: `v15_1_qwen3_4b_gpu1_20261219_1358`
Scope: ARC-C. Target whole-model storage saving: 40%; actual saving: 40.013060%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. Initial allocations were not saved separately, so initial counts and differences are unavailable.

![Recorded final low-bit neuron counts](arcc_save_0.4_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 |  | 6903 | 2825 | 70.96% |  |
| 1 |  | 6902 | 2826 | 70.95% |  |
| 2 |  | 6903 | 2825 | 70.96% |  |
| 3 |  | 6901 | 2827 | 70.94% |  |
| 4 |  | 6902 | 2826 | 70.95% |  |
| 5 |  | 6903 | 2825 | 70.96% |  |
| 6 |  | 6901 | 2827 | 70.94% |  |
| 7 |  | 6903 | 2825 | 70.96% |  |
| 8 |  | 6903 | 2825 | 70.96% |  |
| 9 |  | 6903 | 2825 | 70.96% |  |
| 10 |  | 6901 | 2827 | 70.94% |  |
| 11 |  | 6903 | 2825 | 70.96% |  |
| 12 |  | 6901 | 2827 | 70.94% |  |
| 13 |  | 6903 | 2825 | 70.96% |  |
| 14 |  | 6902 | 2826 | 70.95% |  |
| 15 |  | 6903 | 2825 | 70.96% |  |
| 16 |  | 6903 | 2825 | 70.96% |  |
| 17 |  | 6901 | 2827 | 70.94% |  |
| 18 |  | 6903 | 2825 | 70.96% |  |
| 19 |  | 6901 | 2827 | 70.94% |  |
| 20 |  | 6902 | 2826 | 70.95% |  |
| 21 |  | 6902 | 2826 | 70.95% |  |
| 22 |  | 6903 | 2825 | 70.96% |  |
| 23 |  | 6901 | 2827 | 70.94% |  |
| 24 |  | 6902 | 2826 | 70.95% |  |
| 25 |  | 6901 | 2827 | 70.94% |  |
| 26 |  | 6901 | 2827 | 70.94% |  |
| 27 |  | 6903 | 2825 | 70.96% |  |
| 28 |  | 6901 | 2827 | 70.94% |  |
| 29 |  | 6904 | 2824 | 70.97% |  |
| 30 |  | 6901 | 2827 | 70.94% |  |
| 31 |  | 6903 | 2825 | 70.96% |  |
| 32 |  | 6904 | 2824 | 70.97% |  |
| 33 |  | 6901 | 2827 | 70.94% |  |
| 34 |  | 6902 | 2826 | 70.95% |  |
| 35 |  | 6904 | 2824 | 70.97% |  |

[CSV data](arcc_save_0.4_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.4_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15_1/Qwen3-4B/arcc/save_0.4/v15_1_qwen3_4b_gpu1_20261219_1358_arcc_save_0.4/compression.json`.

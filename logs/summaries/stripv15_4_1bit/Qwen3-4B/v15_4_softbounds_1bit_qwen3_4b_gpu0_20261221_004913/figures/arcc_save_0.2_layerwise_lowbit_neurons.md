# V15.4 1-bit layerwise MLP neuron allocation

Run: `v15_4_softbounds_1bit_qwen3_4b_gpu0_20261221_004913`
Scope: ARC-C. Target whole-model storage saving: 20%; actual saving: 20.016434%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. The orange curve shows recorded initialization in the same panel as the final-count bars.

![Recorded final low-bit neuron counts](arcc_save_0.2_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 | 3984 | 3984 | 5744 | 40.95% | 0 |
| 1 | 3984 | 3984 | 5744 | 40.95% | 0 |
| 2 | 3984 | 3984 | 5744 | 40.95% | 0 |
| 3 | 3344 | 3408 | 6320 | 35.03% | 64 |
| 4 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 5 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 6 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 7 | 2448 | 2448 | 7280 | 25.16% | 0 |
| 8 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 9 | 2832 | 2832 | 6896 | 29.11% | 0 |
| 10 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 11 | 2448 | 2448 | 7280 | 25.16% | 0 |
| 12 | 2448 | 2448 | 7280 | 25.16% | 0 |
| 13 | 2448 | 2448 | 7280 | 25.16% | 0 |
| 14 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 15 | 3152 | 3152 | 6576 | 32.40% | 0 |
| 16 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 17 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 18 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 19 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 20 | 2640 | 2640 | 7088 | 27.14% | 0 |
| 21 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 22 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 23 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 24 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 25 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 26 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 27 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 28 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 29 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 30 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 31 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 32 | 3216 | 3216 | 6512 | 33.06% | 0 |
| 33 | 3216 | 3152 | 6576 | 32.40% | -64 |
| 34 | 4048 | 4048 | 5680 | 41.61% | 0 |
| 35 | 4048 | 4048 | 5680 | 41.61% | 0 |

[CSV data](arcc_save_0.2_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.2_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15_4_1bit/Qwen3-4B/arcc/save_0.2/v15_4_softbounds_1bit_qwen3_4b_gpu0_20261221_004913_arcc_save_0.2/compression.json`.

Preferred MLP low-bit fraction per layer: 24.7944% to 41.3240%; reference fraction: 33.0592%. Final soft-bound penalty: 6.73800703502925e-05. Bounds are soft preferences; actual deviations are retained in the CSV.

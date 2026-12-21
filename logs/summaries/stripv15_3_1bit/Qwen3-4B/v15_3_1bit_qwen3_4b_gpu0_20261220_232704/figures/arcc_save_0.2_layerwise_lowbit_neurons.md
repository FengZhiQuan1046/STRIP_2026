# V15.3 1-bit layerwise MLP neuron allocation

Run: `v15_3_1bit_qwen3_4b_gpu0_20261220_232704`
Scope: ARC-C. Target whole-model storage saving: 20%; actual saving: 20.013166%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. The orange curve shows recorded initialization in the same panel as the final-count bars.

![Recorded final low-bit neuron counts](arcc_save_0.2_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 | 7012 | 7076 | 2652 | 72.74% | 64 |
| 1 | 9209 | 9209 | 519 | 94.66% | 0 |
| 2 | 5383 | 5383 | 4345 | 55.34% | 0 |
| 3 | 5215 | 5215 | 4513 | 53.61% | 0 |
| 4 | 3700 | 3700 | 6028 | 38.03% | 0 |
| 5 | 1188 | 1188 | 8540 | 12.21% | 0 |
| 6 | 6597 | 6597 | 3131 | 67.81% | 0 |
| 7 | 99 | 99 | 9629 | 1.02% | 0 |
| 8 | 593 | 593 | 9135 | 6.10% | 0 |
| 9 | 266 | 266 | 9462 | 2.73% | 0 |
| 10 | 445 | 445 | 9283 | 4.57% | 0 |
| 11 | 159 | 159 | 9569 | 1.63% | 0 |
| 12 | 348 | 348 | 9380 | 3.58% | 0 |
| 13 | 179 | 179 | 9549 | 1.84% | 0 |
| 14 | 1738 | 1738 | 7990 | 17.87% | 0 |
| 15 | 557 | 557 | 9171 | 5.73% | 0 |
| 16 | 3243 | 3243 | 6485 | 33.34% | 0 |
| 17 | 822 | 822 | 8906 | 8.45% | 0 |
| 18 | 4157 | 4157 | 5571 | 42.73% | 0 |
| 19 | 1824 | 1824 | 7904 | 18.75% | 0 |
| 20 | 611 | 611 | 9117 | 6.28% | 0 |
| 21 | 2213 | 2213 | 7515 | 22.75% | 0 |
| 22 | 1802 | 1802 | 7926 | 18.52% | 0 |
| 23 | 3574 | 3574 | 6154 | 36.74% | 0 |
| 24 | 2582 | 2582 | 7146 | 26.54% | 0 |
| 25 | 2875 | 2875 | 6853 | 29.55% | 0 |
| 26 | 2936 | 2936 | 6792 | 30.18% | 0 |
| 27 | 3187 | 3187 | 6541 | 32.76% | 0 |
| 28 | 3826 | 3826 | 5902 | 39.33% | 0 |
| 29 | 4255 | 4255 | 5473 | 43.74% | 0 |
| 30 | 4459 | 4459 | 5269 | 45.84% | 0 |
| 31 | 4006 | 4006 | 5722 | 41.18% | 0 |
| 32 | 4315 | 4315 | 5413 | 44.36% | 0 |
| 33 | 5547 | 5547 | 4181 | 57.02% | 0 |
| 34 | 8118 | 8054 | 1674 | 82.79% | -64 |
| 35 | 8690 | 8690 | 1038 | 89.33% | 0 |

[CSV data](arcc_save_0.2_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.2_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15_3_1bit/Qwen3-4B/arcc/save_0.2/v15_3_1bit_qwen3_4b_gpu0_20261220_232704_arcc_save_0.2/compression.json`.

# V15.0 2-bit layerwise MLP neuron allocation

Run: `v15_qwen3_4b_gpu1_20261219_012310`
Scope: ARC-C evaluation (shared calibration). Target whole-model storage saving: 30%; actual saving: 30.000012%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. Initial allocations were not saved separately, so initial counts and differences are unavailable. V15.0 uses a shared eight-task calibration checkpoint; this is the same checkpoint evaluated on ARC-C, not an ARC-C-specific calibration.

![Recorded final low-bit neuron counts](arcc_save_0.3_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 |  | 2557 | 7171 | 26.28% |  |
| 1 |  | 9726 | 2 | 99.98% |  |
| 2 |  | 9728 | 0 | 100.00% |  |
| 3 |  | 3635 | 6093 | 37.37% |  |
| 4 |  | 2575 | 7153 | 26.47% |  |
| 5 |  | 2575 | 7153 | 26.47% |  |
| 6 |  | 8475 | 1253 | 87.12% |  |
| 7 |  | 8466 | 1262 | 87.03% |  |
| 8 |  | 6362 | 3366 | 65.40% |  |
| 9 |  | 6377 | 3351 | 65.55% |  |
| 10 |  | 6494 | 3234 | 66.76% |  |
| 11 |  | 6442 | 3286 | 66.22% |  |
| 12 |  | 6492 | 3236 | 66.74% |  |
| 13 |  | 6395 | 3333 | 65.74% |  |
| 14 |  | 6723 | 3005 | 69.11% |  |
| 15 |  | 6890 | 2838 | 70.83% |  |
| 16 |  | 6900 | 2828 | 70.93% |  |
| 17 |  | 7581 | 2147 | 77.93% |  |
| 18 |  | 7162 | 2566 | 73.62% |  |
| 19 |  | 6721 | 3007 | 69.09% |  |
| 20 |  | 6445 | 3283 | 66.25% |  |
| 21 |  | 5837 | 3891 | 60.00% |  |
| 22 |  | 5144 | 4584 | 52.88% |  |
| 23 |  | 4509 | 5219 | 46.35% |  |
| 24 |  | 4220 | 5508 | 43.38% |  |
| 25 |  | 3893 | 5835 | 40.02% |  |
| 26 |  | 3601 | 6127 | 37.02% |  |
| 27 |  | 3296 | 6432 | 33.88% |  |
| 28 |  | 2950 | 6778 | 30.32% |  |
| 29 |  | 2683 | 7045 | 27.58% |  |
| 30 |  | 2573 | 7155 | 26.45% |  |
| 31 |  | 2575 | 7153 | 26.47% |  |
| 32 |  | 2575 | 7153 | 26.47% |  |
| 33 |  | 2574 | 7154 | 26.46% |  |
| 34 |  | 2573 | 7155 | 26.45% |  |
| 35 |  | 2573 | 7155 | 26.45% |  |

[CSV data](arcc_save_0.3_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.3_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15/Qwen3-4B/save_0p3/v15_qwen3_4b_gpu1_20261219_012310/budget.json`.

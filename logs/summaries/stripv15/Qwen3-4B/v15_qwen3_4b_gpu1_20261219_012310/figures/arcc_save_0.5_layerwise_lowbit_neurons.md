# V15.0 2-bit layerwise MLP neuron allocation

Run: `v15_qwen3_4b_gpu1_20261219_012310`
Scope: ARC-C evaluation (shared calibration). Target whole-model storage saving: 50%; actual saving: 50.000107%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. Initial allocations were not saved separately, so initial counts and differences are unavailable. V15.0 uses a shared eight-task calibration checkpoint; this is the same checkpoint evaluated on ARC-C, not an ARC-C-specific calibration.

![Recorded final low-bit neuron counts](arcc_save_0.5_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 |  | 4261 | 5467 | 43.80% |  |
| 1 |  | 9726 | 2 | 99.98% |  |
| 2 |  | 9728 | 0 | 100.00% |  |
| 3 |  | 6346 | 3382 | 65.23% |  |
| 4 |  | 4492 | 5236 | 46.18% |  |
| 5 |  | 4492 | 5236 | 46.18% |  |
| 6 |  | 9726 | 2 | 99.98% |  |
| 7 |  | 9726 | 2 | 99.98% |  |
| 8 |  | 9726 | 2 | 99.98% |  |
| 9 |  | 9727 | 1 | 99.99% |  |
| 10 |  | 9728 | 0 | 100.00% |  |
| 11 |  | 9726 | 2 | 99.98% |  |
| 12 |  | 9727 | 1 | 99.99% |  |
| 13 |  | 9726 | 2 | 99.98% |  |
| 14 |  | 9726 | 2 | 99.98% |  |
| 15 |  | 9726 | 2 | 99.98% |  |
| 16 |  | 9726 | 2 | 99.98% |  |
| 17 |  | 9726 | 2 | 99.98% |  |
| 18 |  | 9728 | 0 | 100.00% |  |
| 19 |  | 9726 | 2 | 99.98% |  |
| 20 |  | 9726 | 2 | 99.98% |  |
| 21 |  | 9727 | 1 | 99.99% |  |
| 22 |  | 9726 | 2 | 99.98% |  |
| 23 |  | 9727 | 1 | 99.99% |  |
| 24 |  | 9726 | 2 | 99.98% |  |
| 25 |  | 9728 | 0 | 100.00% |  |
| 26 |  | 9727 | 1 | 99.99% |  |
| 27 |  | 9078 | 650 | 93.32% |  |
| 28 |  | 8122 | 1606 | 83.49% |  |
| 29 |  | 7392 | 2336 | 75.99% |  |
| 30 |  | 7083 | 2645 | 72.81% |  |
| 31 |  | 7083 | 2645 | 72.81% |  |
| 32 |  | 7085 | 2643 | 72.83% |  |
| 33 |  | 7086 | 2642 | 72.84% |  |
| 34 |  | 7085 | 2643 | 72.83% |  |
| 35 |  | 7084 | 2644 | 72.82% |  |

[CSV data](arcc_save_0.5_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.5_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15/Qwen3-4B/save_0p5/v15_qwen3_4b_gpu1_20261219_012310/budget.json`.

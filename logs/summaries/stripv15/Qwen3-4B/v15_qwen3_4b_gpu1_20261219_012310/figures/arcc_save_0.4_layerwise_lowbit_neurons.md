# V15.0 2-bit layerwise MLP neuron allocation

Run: `v15_qwen3_4b_gpu1_20261219_012310`
Scope: ARC-C evaluation (shared calibration). Target whole-model storage saving: 40%; actual saving: 40.000435%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. Initial allocations were not saved separately, so initial counts and differences are unavailable. V15.0 uses a shared eight-task calibration checkpoint; this is the same checkpoint evaluated on ARC-C, not an ARC-C-specific calibration.

![Recorded final low-bit neuron counts](arcc_save_0.4_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 |  | 3410 | 6318 | 35.05% |  |
| 1 |  | 9726 | 2 | 99.98% |  |
| 2 |  | 9728 | 0 | 100.00% |  |
| 3 |  | 4988 | 4740 | 51.27% |  |
| 4 |  | 3533 | 6195 | 36.32% |  |
| 5 |  | 3531 | 6197 | 36.30% |  |
| 6 |  | 9726 | 2 | 99.98% |  |
| 7 |  | 9726 | 2 | 99.98% |  |
| 8 |  | 8908 | 820 | 91.57% |  |
| 9 |  | 8930 | 798 | 91.80% |  |
| 10 |  | 9092 | 636 | 93.46% |  |
| 11 |  | 9017 | 711 | 92.69% |  |
| 12 |  | 9094 | 634 | 93.48% |  |
| 13 |  | 8956 | 772 | 92.06% |  |
| 14 |  | 9414 | 314 | 96.77% |  |
| 15 |  | 9645 | 83 | 99.15% |  |
| 16 |  | 9660 | 68 | 99.30% |  |
| 17 |  | 9728 | 0 | 100.00% |  |
| 18 |  | 9727 | 1 | 99.99% |  |
| 19 |  | 9531 | 197 | 97.97% |  |
| 20 |  | 9144 | 584 | 94.00% |  |
| 21 |  | 8280 | 1448 | 85.12% |  |
| 22 |  | 7293 | 2435 | 74.97% |  |
| 23 |  | 6393 | 3335 | 65.72% |  |
| 24 |  | 5988 | 3740 | 61.55% |  |
| 25 |  | 5526 | 4202 | 56.81% |  |
| 26 |  | 5104 | 4624 | 52.47% |  |
| 27 |  | 4676 | 5052 | 48.07% |  |
| 28 |  | 4185 | 5543 | 43.02% |  |
| 29 |  | 3807 | 5921 | 39.13% |  |
| 30 |  | 3648 | 6080 | 37.50% |  |
| 31 |  | 3649 | 6079 | 37.51% |  |
| 32 |  | 3648 | 6080 | 37.50% |  |
| 33 |  | 3650 | 6078 | 37.52% |  |
| 34 |  | 3651 | 6077 | 37.53% |  |
| 35 |  | 3648 | 6080 | 37.50% |  |

[CSV data](arcc_save_0.4_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.4_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15/Qwen3-4B/save_0p4/v15_qwen3_4b_gpu1_20261219_012310/budget.json`.

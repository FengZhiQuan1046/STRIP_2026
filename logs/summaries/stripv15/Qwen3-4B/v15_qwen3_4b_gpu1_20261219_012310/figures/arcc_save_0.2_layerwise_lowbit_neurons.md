# V15.0 2-bit layerwise MLP neuron allocation

Run: `v15_qwen3_4b_gpu1_20261219_012310`
Scope: ARC-C evaluation (shared calibration). Target whole-model storage saving: 20%; actual saving: 20.000377%.

Counts come from the completed compression record. A low-bit neuron retains its Gate/Up rows and matching Down column in quantized form; it remains in the model. Initial allocations were not saved separately, so initial counts and differences are unavailable. V15.0 uses a shared eight-task calibration checkpoint; this is the same checkpoint evaluated on ARC-C, not an ARC-C-specific calibration.

![Recorded final low-bit neuron counts](arcc_save_0.2_layerwise_lowbit_neurons.png)

| Layer | Initial low-bit neurons | Final low-bit neurons | BF16 neurons | Final low-bit fraction | Final minus initial |
| --- | --- | --- | --- | --- | --- |
| 0 |  | 1706 | 8022 | 17.54% |  |
| 1 |  | 6815 | 2913 | 70.06% |  |
| 2 |  | 6816 | 2912 | 70.07% |  |
| 3 |  | 2408 | 7320 | 24.75% |  |
| 4 |  | 1704 | 8024 | 17.52% |  |
| 5 |  | 1704 | 8024 | 17.52% |  |
| 6 |  | 5617 | 4111 | 57.74% |  |
| 7 |  | 5610 | 4118 | 57.67% |  |
| 8 |  | 4214 | 5514 | 43.32% |  |
| 9 |  | 4228 | 5500 | 43.46% |  |
| 10 |  | 4303 | 5425 | 44.23% |  |
| 11 |  | 4269 | 5459 | 43.88% |  |
| 12 |  | 4306 | 5422 | 44.26% |  |
| 13 |  | 4242 | 5486 | 43.61% |  |
| 14 |  | 4454 | 5274 | 45.79% |  |
| 15 |  | 4568 | 5160 | 46.96% |  |
| 16 |  | 4574 | 5154 | 47.02% |  |
| 17 |  | 5025 | 4703 | 51.66% |  |
| 18 |  | 4749 | 4979 | 48.82% |  |
| 19 |  | 4454 | 5274 | 45.79% |  |
| 20 |  | 4271 | 5457 | 43.90% |  |
| 21 |  | 3869 | 5859 | 39.77% |  |
| 22 |  | 3410 | 6318 | 35.05% |  |
| 23 |  | 2986 | 6742 | 30.69% |  |
| 24 |  | 2799 | 6929 | 28.77% |  |
| 25 |  | 2583 | 7145 | 26.55% |  |
| 26 |  | 2386 | 7342 | 24.53% |  |
| 27 |  | 2185 | 7543 | 22.46% |  |
| 28 |  | 1956 | 7772 | 20.11% |  |
| 29 |  | 1779 | 7949 | 18.29% |  |
| 30 |  | 1706 | 8022 | 17.54% |  |
| 31 |  | 1704 | 8024 | 17.52% |  |
| 32 |  | 1703 | 8025 | 17.51% |  |
| 33 |  | 1704 | 8024 | 17.52% |  |
| 34 |  | 1704 | 8024 | 17.52% |  |
| 35 |  | 1709 | 8019 | 17.57% |  |

[CSV data](arcc_save_0.2_layerwise_lowbit_neurons.csv) · [PDF figure](arcc_save_0.2_layerwise_lowbit_neurons.pdf)

Source: `outputs/stripv15/Qwen3-4B/save_0p2/v15_qwen3_4b_gpu1_20261219_012310/budget.json`.

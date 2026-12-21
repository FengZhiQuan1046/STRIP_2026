# V15.1 2-bit layerwise neuron allocation

Run: `v15_1_qwen3_4b_gpu1_20261219_1358`
Snapshot: 2026-12-20T23:56:50+08:00

Single-panel final-count bars use the same absolute count scale across versions; no lower initialization or difference panel is included. Every chart uses recorded committed counts from a completed compression artifact. An absent chart means the compression record is not yet complete. Official accuracy evaluation may still be running. Recorded initial counts are shown when present; missing initial counts are explicitly marked unavailable.

![Per-layer final low-bit neuron counts](arcc_save_0.2_layerwise_lowbit_neurons.png)

| Dataset scope | Storage saving target | Minimum neurons | Maximum neurons | Low-bit neuron fraction | Chart | Table and data |
| --- | --- | --- | --- | --- | --- | --- |
| ARC-C | 20% | 3450 | 3454 | 35.488% | [PNG](arcc_save_0.2_layerwise_lowbit_neurons.png) | [Table, CSV and PDF](arcc_save_0.2_layerwise_lowbit_neurons.md) |
| ARC-C | 30% | 5175 | 5179 | 53.220% | [PNG](arcc_save_0.3_layerwise_lowbit_neurons.png) | [Table, CSV and PDF](arcc_save_0.3_layerwise_lowbit_neurons.md) |
| ARC-C | 40% | 6901 | 6904 | 70.952% | [PNG](arcc_save_0.4_layerwise_lowbit_neurons.png) | [Table, CSV and PDF](arcc_save_0.4_layerwise_lowbit_neurons.md) |
| ARC-C | 50% | 8626 | 8628 | 88.685% | [PNG](arcc_save_0.5_layerwise_lowbit_neurons.png) | [Table, CSV and PDF](arcc_save_0.5_layerwise_lowbit_neurons.md) |

Aggregate data: [Per-layer CSV](layerwise_neuron_counts.csv), [Summary CSV](neuron_allocation_summary.csv).

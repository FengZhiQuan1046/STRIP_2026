# V15.0 2-bit layerwise neuron allocation

Run: `v15_qwen3_4b_gpu1_20261219_012310`
Snapshot: 2026-12-20T23:56:47+08:00

Single-panel final-count bars use the same absolute count scale across versions; no lower initialization or difference panel is included. Every chart uses recorded committed counts from a completed compression artifact. An absent chart means the compression record is not yet complete. Official accuracy evaluation may still be running. Recorded initial counts are shown when present; missing initial counts are explicitly marked unavailable.

![Per-layer final low-bit neuron counts](arcc_save_0.2_layerwise_lowbit_neurons.png)

| Dataset scope | Storage saving target | Minimum neurons | Maximum neurons | Low-bit neuron fraction | Chart | Table and data |
| --- | --- | --- | --- | --- | --- | --- |
| ARC-C (shared calibration) | 20% | 1703 | 6816 | 35.470% | [PNG](arcc_save_0.2_layerwise_lowbit_neurons.png) | [Table, CSV and PDF](arcc_save_0.2_layerwise_lowbit_neurons.md) |
| ARC-C (shared calibration) | 30% | 2557 | 9728 | 53.196% | [PNG](arcc_save_0.3_layerwise_lowbit_neurons.png) | [Table, CSV and PDF](arcc_save_0.3_layerwise_lowbit_neurons.md) |
| ARC-C (shared calibration) | 40% | 3410 | 9728 | 70.918% | [PNG](arcc_save_0.4_layerwise_lowbit_neurons.png) | [Table, CSV and PDF](arcc_save_0.4_layerwise_lowbit_neurons.md) |
| ARC-C (shared calibration) | 50% | 4261 | 9728 | 88.633% | [PNG](arcc_save_0.5_layerwise_lowbit_neurons.png) | [Table, CSV and PDF](arcc_save_0.5_layerwise_lowbit_neurons.md) |

Aggregate data: [Per-layer CSV](layerwise_neuron_counts.csv), [Summary CSV](neuron_allocation_summary.csv).

# V15.1 1-bit layerwise neuron allocation

Run: `v15_1_1bit_qwen3_4b_gpu1_20261220_152510`
Snapshot: 2026-12-20T23:56:48+08:00

Single-panel final-count bars use the same absolute count scale across versions; no lower initialization or difference panel is included. Every chart uses recorded committed counts from a completed compression artifact. An absent chart means the compression record is not yet complete. Official accuracy evaluation may still be running. Recorded initial counts are shown when present; missing initial counts are explicitly marked unavailable.

![Per-layer final low-bit neuron counts](arcc_save_0.2_layerwise_lowbit_neurons.png)

| Dataset scope | Storage saving target | Minimum neurons | Maximum neurons | Low-bit neuron fraction | Chart | Table and data |
| --- | --- | --- | --- | --- | --- | --- |
| ARC-C | 20% | 3214 | 3217 | 33.054% | [PNG](arcc_save_0.2_layerwise_lowbit_neurons.png) | [Table, CSV and PDF](arcc_save_0.2_layerwise_lowbit_neurons.md) |
| ARC-C | 30% | 4820 | 4824 | 49.560% | [PNG](arcc_save_0.3_layerwise_lowbit_neurons.png) | [Table, CSV and PDF](arcc_save_0.3_layerwise_lowbit_neurons.md) |
| ARC-C | 40% | 6425 | 6428 | 66.066% | [PNG](arcc_save_0.4_layerwise_lowbit_neurons.png) | [Table, CSV and PDF](arcc_save_0.4_layerwise_lowbit_neurons.md) |
| ARC-C | 50% | 8031 | 8037 | 82.571% | [PNG](arcc_save_0.5_layerwise_lowbit_neurons.png) | [Table, CSV and PDF](arcc_save_0.5_layerwise_lowbit_neurons.md) |

Aggregate data: [Per-layer CSV](layerwise_neuron_counts.csv), [Summary CSV](neuron_allocation_summary.csv).

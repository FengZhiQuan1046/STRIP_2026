# V15.4 1-bit layerwise neuron allocation

Run: `v15_4_softbounds_1bit_qwen3_4b_gpu0_20261221_004913`
Snapshot: 2026-12-21T00:58:35+08:00

Single-panel final-count bars use the same absolute count scale across versions; no lower initialization or difference panel is included. Every chart uses recorded committed counts from a completed compression artifact. An absent chart means the compression record is not yet complete. Official accuracy evaluation may still be running. Recorded initial counts are shown when present; missing initial counts are explicitly marked unavailable.

![Per-layer final low-bit neuron counts](arcc_save_0.2_layerwise_lowbit_neurons.png)

| Dataset scope | Storage saving target | Minimum neurons | Maximum neurons | Low-bit neuron fraction | Chart | Table and data |
| --- | --- | --- | --- | --- | --- | --- |
| ARC-C | 20% | 2448 | 4048 | 33.059% | [PNG](arcc_save_0.2_layerwise_lowbit_neurons.png) | [Table, CSV and PDF](arcc_save_0.2_layerwise_lowbit_neurons.md) |

Aggregate data: [Per-layer CSV](layerwise_neuron_counts.csv), [Summary CSV](neuron_allocation_summary.csv).

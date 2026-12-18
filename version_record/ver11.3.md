# v11.3: Global INT4 ratio sweep and additional model families

## Identity and status

Historical experiment family. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Generalize the global INT4 intermediate-channel fraction from 0.5 to 0.1, 0.3, 0.5, 0.7 and 0.9. Fractions count channels globally; they are neither a per-layer quota nor whole-model byte savings. Retain coupled BF16/INT4 branches. Extend the reasoning queues beyond Qwen3 to LLaMA-3.1-8B, LLaMA-2-7B and Mistral-7B-v0.3. Model substitutions and concurrent queues are experiment settings, not new compression equations. Early ratio sweeps used intermediate evaluation/reporting and were subsequently restarted under the final-only protocol.

## Evidence

- [cmd/stripv11_reasoning/ratio_sweep_gpu1.sh](../cmd/stripv11_reasoning/ratio_sweep_gpu1.sh)
- [cmd/stripv11_reasoning/model_ratios_gpu0.py](../cmd/stripv11_reasoning/model_ratios_gpu0.py)
- [logs/launches/stripv11/ratio_sweep_20261217_005916_1822510](../logs/launches/stripv11/ratio_sweep_20261217_005916_1822510)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

[Revision index](revision_index.md) · [Previous](ver11.2.md) · [Next](ver11.4.md)

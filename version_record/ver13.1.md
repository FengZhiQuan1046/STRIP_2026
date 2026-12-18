# v13.1: GISP likelihood evaluation and accelerated MLP methods

## Identity and status

Historical production experiment family. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Introduce a separate V13 entry point and outputs for GISP zero-shot continuation scoring, V11-style channel ratio compression, V12 equal-thirds component methods, and BF16/INT8/INT4 MLP baselines. Integrate packed-weight acceleration and measure accuracy/resources on the same compressed representation. Default attention is unchanged. This was the intended GISP alignment, not a claim that all later-discovered dataset defects were already corrected: in particular the native SIQA choice-template issue and later V14 calibration corrections must remain identifiable.

## Evidence

- [logs/launches/stripv13/v13_gisp_accel_20261217_153430](../logs/launches/stripv13/v13_gisp_accel_20261217_153430)
- [run_stripv13.py](../run_stripv13.py)
- [stripv13_eval.py](../methods/stripv13/stripv13_eval.py)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

[Revision index](revision_index.md) · [Next](ver13.2.md)

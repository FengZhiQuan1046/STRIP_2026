# v14.6: Native GISP OpenBookQA calibration and evaluation audit

## Identity and status

Historical dedicated dataset-correction experiment. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Align OBQA with native GISP construction: preserve all four choices and the native context/continuation and scoring conventions; use training-only calibration and disjoint search/verification. Run Qwen3-4B baselines and targets 0.2/0.3 as a new run. Do not infer the algorithm executed from the current obqa_gisp.py launcher, which has since changed: use this campaign source snapshot/fingerprint. Later protected-policy code and all-eight-task corrections cannot be retroactively attached to these scores.

## Evidence

- [logs/launches/stripv14/v14_obqa_gisp_exact_qwen3_4b_20261218_093617](../logs/launches/stripv14/v14_obqa_gisp_exact_qwen3_4b_20261218_093617)
- [stripv14/gisp_obqa.py](../methods/stripv14/gisp_obqa.py)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

[Revision index](revision_index.md) · [Previous](ver14.5.md) · [Next](ver14.7.md)

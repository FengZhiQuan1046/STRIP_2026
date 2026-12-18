# v14.8: All-eight-task GISP data and scoring alignment

## Identity and status

Implemented and audited input/evaluation revision; compression policy remains v2. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Extend the native calibration bridge beyond OBQA to all seven available GISP builders. Add a documented task-derived SIQA builder and fix its literal answer templates. Preserve BoolQ passages, HellaSwag cleaning, Winogrande answer-type normalization and variable 2/3/4/5-choice groups. Use complete-question fit/selection splits. Audit 22,419 official inputs/golds and 147,580 training labels; tiny-model scoring parity is sampled, not a full pretrained evaluation. Retain native acc/acc_norm separately. This changes evaluation provenance and requires fresh runs.

## Evidence

- [logs/verification/stripv14/gisp_all_datasets/dataset_protocol_audit.csv](../logs/verification/stripv14/gisp_all_datasets/dataset_protocol_audit.csv)
- [stripv14/gisp_data.py](../methods/stripv14/gisp_data.py)
- [stripv14/evaluation.py](../methods/stripv14/evaluation.py)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

[Revision index](revision_index.md) · [Previous](ver14.7.md) · [Next](ver14.9.md)

# v14.1: Attention-first structural whole-model compression

## Identity and status

Historical initial structural experiment. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Target total deployed weight savings relative to BF16, with attention reduced first and remaining savings supplied by structural MLP channel removal. Compile reduced Q/K/V/O projections, keeping O output width equal to the residual hidden size. This earlier structural family differs from both later joint allocation and the BF16/INT4 hybrid. Targets 0.2/0.3/0.4/0.5 in these preserved runs mean storage savings, not literal model parameter deletion fractions.

## Evidence

- [logs/launches/stripv14/v14_qwen3_history_20261218_010407](../logs/launches/stripv14/v14_qwen3_history_20261218_010407)
- [stripv14/runtime.py](../methods/stripv14/runtime.py)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

[Revision index](revision_index.md) · [Next](ver14.2.md)

# v13.2: Attention KV-group pruning with ratio MLP compression

## Identity and status

Implemented optional production extension; full experiment completion not inferred. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

After ratio-method MLP conversion, prune complete KV groups and all query heads sharing each group. Remove Q/K/V rows and matching O columns, retaining original per-head dimensions, RoPE coordinates and GQA sharing. Use group output contributions for adaptive global allocation. This reduces head counts, unlike V14 reducing dimensions inside heads. The optional extension is implemented; the separate latency pilot below is the preserved measured attention-pruning run.

## Evidence

- [stripv13_attention.py](../methods/stripv13/stripv13_attention.py)
- [version_record/ver13.md](ver13.md)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

[Revision index](revision_index.md) · [Previous](ver13.1.md) · [Next](ver13.3.md)

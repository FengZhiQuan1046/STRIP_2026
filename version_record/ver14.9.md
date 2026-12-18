# v14.9: Scores-only four-ratio parallel campaign

## Identity and status

Historical launched execution-protocol revision; compression algorithm remains v2. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

Disable warm forward profiling and evaluation latency/memory collection. Run ratio 0.2 and 0.3 concurrently on GPU0 and ratio 0.4 and 0.5 concurrently on GPU1. Each ratio independently queues Qwen3-4B, 8B and 14B. Replace the initially mistaken two sequential-ratio lanes. Set a local campaign deadline of 2026-12-18 12:30 Asia/Taipei; completed dataset files are retained and interrupted tasks do not become scores. This is a scheduling/resource protocol change, not evidence of a new selection objective or successful completion.

## Evidence

- [logs/launches/stripv14/v14_gisp_all_deu_kl_scores_only_20261218_111151](../logs/launches/stripv14/v14_gisp_all_deu_kl_scores_only_20261218_111151)
- [logs/launches/stripv14/v14_gisp_deu_kl_parallel_scores_20261218_111338](../logs/launches/stripv14/v14_gisp_deu_kl_parallel_scores_20261218_111338)
- [cmd/stripv14_reasoning/deadline.py](../cmd/stripv14_reasoning/deadline.py)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

[Revision index](revision_index.md) · [Previous](ver14.8.md) · [Next](ver14.10.md)

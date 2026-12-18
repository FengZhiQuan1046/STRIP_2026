# v11.1: Early MLP-only ratio search

## Identity and status

Historical experiment; partial logs survive. Decimal numbering is retrospective; the historical run names remain unchanged.

## Method and change

The early MLP-only experiment searched separate Up and Down ratios (0.75, 0.5 and 0.25) and format precision candidates (4 or 16 bits), including quantization clips 1.0 and 0.99. Search records contain teacher KL, accuracy and margin. This predates the explicit coupled-channel global-half split; do not reinterpret its up_ratio/down_ratio as the final global INT4 channel fraction. The surviving log does not establish the exact executable matrix representation or successful completion, so a fully reconstructed historical forward is not claimed.

## Evidence

- [logs/stripv11/Qwen3-4B/arcc/stripv11_mlp_only_qwen3-4b_20261214_031913_1507191/logging_stripv11.log](../logs/stripv11/Qwen3-4B/arcc/stripv11/stripv11_mlp_only_qwen3-4b_20261214_031913_1507191/logging_stripv11.log)

## Comparison limits

Use the source/configuration and evaluation protocol of each historical run. Do not reuse current implementation details to fill missing historical evidence. No new experiment was run to create this record. Missing, stopped or failed results are not zeros.

[Revision index](revision_index.md) · [Next](ver11.2.md)

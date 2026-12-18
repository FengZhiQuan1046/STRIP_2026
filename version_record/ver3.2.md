# v3.2: Native spectral gains, FP32 SVD and latent KV compression

## Identity and status

Implemented reference; preserved FP32-SVD launch logs.

This decimal ID is retrospective documentation. Historical run IDs, modes and export schemas remain unchanged. Branches and reporting revisions can coexist; numbering does not assert that every current default follows the newest attempted branch.

## Method and change

Replace free A/B recovery with a fixed native SVD bank and train gains on a selected subset of original directions. The effective projection is W_hat = U_S diag(sigma_S * (1 + alpha_S)) V_S^T. Gain selection may use activation statistics; deletion proposals use fitted gain trajectories and calibration signals. Include Q/K/V/O/Up/Down, leaving Gate frozen. The backbone-only mode measures weights; integrated kv_cache mode also stores shared native V coordinates and a compressed post-RoPE key representation. Paired gain recovery compares proposed and reference models under matched short recovery, with rollback on failure. Rank reduction, cache-byte reduction and measured latency are distinct claims. The new export schema is stripv3-scaling-v2.

## Evidence

- [logs/stripv3](../logs/stripv3)
- [cmd/stripv3_reasoning](../cmd/stripv3_reasoning)
- [stripv3_runtime.py](../methods/stripv3/stripv3_runtime.py)
- [version_record/STRIPv3.md](STRIPv3.md)

## Retained run examples

- [stripv3_fp32svd_predictions_20261030_010025](../npz_artifacts/logs/stripv3/arcc/stripv3_fp32svd_predictions_20261030_010025/logging_stripv3.log)

## Evaluation and limitations

A retained launch/log proves an attempt, not completion or a favorable result. Read the saved configuration, prompt, data split, model, executed phases and metrics before comparing scores. Do not substitute later GISP evaluation or current runtime behavior for missing historical evidence. No experiment was run for this documentation update.

Retention counts, executable factor storage, whole-model byte savings and measured GPU peaks are different quantities. A dense masked matrix does not by itself save persistent weight bytes.

[Base V3 specification](ver3.md) · [Revision index](revision_index.md) · [Previous](ver3.1.md) · [Next](ver3.3.md)

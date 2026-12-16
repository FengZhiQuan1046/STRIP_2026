# Whole-model precision-stage evaluation

v12_precision_stages_v3 | complete-model 16 > 8 > 4 > 2

Original dense BF16 is a separate reference. Every SVD stage evaluates the complete original labeled split.
The allocation is fixed from teacher calibration. At stage s, each component uses max(final assigned bits, s). Components therefore stop at their final precision; an INT2 component passes through 16, 8 and 4 first. Stage 2 is the final mixed-precision model, not a claim that every component is INT2.

| Stage | Representation | INT2 / INT4 / INT8 / BF16 components | Full accuracy (%) | Change from previous (pp) | Change from original (pp) | Samples |
|---|---|---|---:|---:|---:|---:|
| original_dense_bf16 | dense | 0 / 0 / 0 / 442368 | 86.30 | +0.00 | +0.00 | 3270 |
| precision_16 | svd | 0 / 0 / 0 / 442368 | 86.09 | -0.21 | -0.21 | 3270 |
| precision_8 | svd | 0 / 0 / 442329 / 39 | 86.21 | +0.12 | -0.09 | 3270 |
| precision_4 | svd | 0 / 438020 / 4309 / 39 | 84.62 | -1.59 | -1.68 | 3270 |
| precision_2 | svd | 257894 / 180126 / 4309 / 39 | 38.32 | -46.30 | -47.98 | 3270 |

![Precision-stage accuracy and changes](precision_stage_scores.png)

CSV/JSON: stage_scores.csv/json. operation_scores.csv is a compatibility copy with the same stage schema. stage_precision_counts.csv records per-layer/per-projection counts. Each completed stage saves its own predictions. Only final stage 2 must meet the dense-INT4 byte budget. Intermediate stages can use more bytes.

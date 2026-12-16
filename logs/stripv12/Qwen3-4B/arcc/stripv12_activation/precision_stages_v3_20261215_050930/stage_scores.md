# Whole-model precision-stage evaluation

v12_precision_stages_v3 | complete-model 16 > 8 > 4 > 2

Original dense BF16 is a separate reference. Every SVD stage evaluates the complete original labeled split.
The allocation is fixed from teacher calibration. At stage s, each component uses max(final assigned bits, s). Components therefore stop at their final precision; an INT2 component passes through 16, 8 and 4 first. Stage 2 is the final mixed-precision model, not a claim that every component is INT2.

| Stage | Representation | INT2 / INT4 / INT8 / BF16 components | Full accuracy (%) | Change from previous (pp) | Change from original (pp) | Samples |
|---|---|---|---:|---:|---:|---:|
| original_dense_bf16 | dense | 0 / 0 / 0 / 276480 | 86.60 | +0.00 | +0.00 | 1172 |
| precision_16 | svd | 0 / 0 / 0 / 276480 | 86.26 | -0.34 | -0.34 | 1172 |
| precision_8 | svd | 0 / 0 / 276459 / 21 | 86.43 | +0.17 | -0.17 | 1172 |
| precision_4 | svd | 0 / 273148 / 3311 / 21 | 82.17 | -4.27 | -4.44 | 1172 |
| precision_2 | svd | 136526 / 136622 / 3311 / 21 | 24.40 | -57.76 | -62.20 | 1172 |

![Precision-stage accuracy and changes](precision_stage_scores.png)

CSV/JSON: stage_scores.csv/json. operation_scores.csv is a compatibility copy with the same stage schema. stage_precision_counts.csv records per-layer/per-projection counts. Each completed stage saves its own predictions. Only final stage 2 must meet the dense-INT4 byte budget. Intermediate stages can use more bytes.

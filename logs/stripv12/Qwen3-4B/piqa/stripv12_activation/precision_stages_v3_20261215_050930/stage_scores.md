# Whole-model precision-stage evaluation

v12_precision_stages_v3 | complete-model 16 > 8 > 4 > 2

Original dense BF16 is a separate reference. Every SVD stage evaluates the complete original labeled split.
The allocation is fixed from teacher calibration. At stage s, each component uses max(final assigned bits, s). Components therefore stop at their final precision; an INT2 component passes through 16, 8 and 4 first. Stage 2 is the final mixed-precision model, not a claim that every component is INT2.

| Stage | Representation | INT2 / INT4 / INT8 / BF16 components | Full accuracy (%) | Change from previous (pp) | Change from original (pp) | Samples |
|---|---|---|---:|---:|---:|---:|
| original_dense_bf16 | dense | 0 / 0 / 0 / 276480 | 73.67 | +0.00 | +0.00 | 1838 |
| precision_16 | svd | 0 / 0 / 0 / 276480 | 73.34 | -0.33 | -0.33 | 1838 |
| precision_8 | svd | 0 / 0 / 276461 / 19 | 74.43 | +1.09 | +0.76 | 1838 |
| precision_4 | svd | 0 / 273137 / 3324 / 19 | 68.17 | -6.26 | -5.50 | 1838 |
| precision_2 | svd | 136540 / 136597 / 3324 / 19 | 49.89 | -18.28 | -23.78 | 1838 |

![Precision-stage accuracy and changes](precision_stage_scores.png)

CSV/JSON: stage_scores.csv/json. operation_scores.csv is a compatibility copy with the same stage schema. stage_precision_counts.csv records per-layer/per-projection counts. Each completed stage saves its own predictions. Only final stage 2 must meet the dense-INT4 byte budget. Intermediate stages can use more bytes.

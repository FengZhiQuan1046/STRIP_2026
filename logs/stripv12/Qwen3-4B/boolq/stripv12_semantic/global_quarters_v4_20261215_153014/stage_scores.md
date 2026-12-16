# Whole-model precision-stage evaluation

v12_global_quarters_v4 | complete-model 16 > 8 > 4 > 2

Original dense BF16 is a separate reference. Every SVD stage evaluates the complete original labeled split.
The allocation is fixed from teacher calibration. At stage s, each component uses max(final assigned bits, s). Components therefore stop at their final precision; an INT2 component passes through 16, 8 and 4 first. Stage 2 is the final mixed-precision model, not a claim that every component is INT2.

| Stage | Representation | INT2 / INT4 / INT8 / BF16 components | Full accuracy (%) | Change from previous (pp) | Change from original (pp) | Samples |
|---|---|---|---:|---:|---:|---:|
| original_dense_bf16 | dense | 0 / 0 / 0 / 276480 | 84.34 | +0.00 | +0.00 | 3270 |
| precision_16 | svd | 0 / 0 / 0 / 276480 | 84.40 | +0.06 | +0.06 | 3270 |
| precision_8 | svd | 0 / 0 / 207360 / 69120 | 84.43 | +0.03 | +0.09 | 3270 |
| precision_4 | svd | 0 / 138240 / 69120 / 69120 | 82.54 | -1.90 | -1.80 | 3270 |
| precision_2 | svd | 69120 / 69120 / 69120 / 69120 | 60.86 | -21.68 | -23.49 | 3270 |

![Precision-stage accuracy and changes](precision_stage_scores.png)

CSV/JSON: stage_scores.csv/json. operation_scores.csv is a compatibility copy with the same stage schema. stage_precision_counts.csv records per-layer/per-projection counts. Each completed stage saves its own predictions. Across the entire model, BF16, INT8, INT4 and INT2 each contain 25% of components; each layer has an adaptive share. No storage cap applies.

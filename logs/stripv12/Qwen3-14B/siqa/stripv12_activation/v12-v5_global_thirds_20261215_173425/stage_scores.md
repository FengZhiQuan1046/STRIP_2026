# Whole-model precision-stage evaluation

v12-v5_global_thirds | complete-model 16 > 8 > 4

Original dense BF16 is a separate reference. Every SVD stage evaluates the complete original labeled split.
The allocation is fixed from teacher calibration. At stage s, each component uses max(final assigned bits, s). Components therefore stop at their final precision; an INT4 component passes through 16 and 8 first. Stage 4 is the final mixed-precision model. INT2 is disabled.

| Stage | Representation | INT2 / INT4 / INT8 / BF16 components | Full accuracy (%) | Change from previous (pp) | Change from original (pp) | Samples |
|---|---|---|---:|---:|---:|---:|
| original_dense_bf16 | dense | 0 / 0 / 0 / 614400 | 76.92 | +0.00 | +0.00 | 1954 |
| precision_16 | svd | 0 / 0 / 0 / 614400 | 76.66 | -0.26 | -0.26 | 1954 |
| precision_8 | svd | 0 / 0 / 409600 / 204800 | 76.46 | -0.20 | -0.46 | 1954 |
| precision_4 | svd | 0 / 204800 / 204800 / 204800 | 75.64 | -0.82 | -1.28 | 1954 |

![Precision-stage accuracy and changes](precision_stage_scores.png)

CSV/JSON: stage_scores.csv/json. operation_scores.csv is a compatibility copy with the same stage schema. stage_precision_counts.csv records per-layer/per-projection counts. Each completed stage saves its own predictions. Across the entire model, BF16, INT8 and INT4 each contain one third of components; each layer has an adaptive share. INT2 is disabled. No storage cap applies.

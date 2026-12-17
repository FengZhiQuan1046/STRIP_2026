# Whole-model precision-stage evaluation

v12-v5_global_thirds | complete-model 16 > 8 > 4

Original dense BF16 is a separate reference. Every SVD stage evaluates the complete original labeled split.
The allocation is fixed from teacher calibration. At stage s, each component uses max(final assigned bits, s). Components therefore stop at their final precision; an INT4 component passes through 16 and 8 first. Stage 4 is the final mixed-precision model. INT2 is disabled.

| Stage | Representation | INT2 / INT4 / INT8 / BF16 components | Full accuracy (%) | Change from previous (pp) | Change from original (pp) | Samples |
|---|---|---|---:|---:|---:|---:|
| original_dense_bf16 | dense | 0 / 0 / 0 / 614400 | 70.56 | +0.00 | +0.00 | 1267 |
| precision_16 | svd | 0 / 0 / 0 / 614400 | 70.17 | -0.39 | -0.39 | 1267 |
| precision_8 | svd | 0 / 0 / 409600 / 204800 | 70.48 | +0.32 | -0.08 | 1267 |
| precision_4 | svd | 0 / 204800 / 204800 / 204800 | 69.93 | -0.55 | -0.63 | 1267 |

![Precision-stage accuracy and changes](precision_stage_scores.png)

CSV/JSON: stage_scores.csv/json. operation_scores.csv is a compatibility copy with the same stage schema. stage_precision_counts.csv records per-layer/per-projection counts. Each completed stage saves its own predictions. Across the entire model, BF16, INT8 and INT4 each contain one third of components; each layer has an adaptive share. INT2 is disabled. No storage cap applies.

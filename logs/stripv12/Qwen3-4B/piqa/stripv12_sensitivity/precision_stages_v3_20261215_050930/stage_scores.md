# Whole-model precision-stage evaluation

v12_precision_stages_v3 | complete-model 16 > 8 > 4 > 2

Original dense BF16 is a separate reference. Every SVD stage evaluates the complete original labeled split.
The allocation is fixed from teacher calibration. At stage s, each component uses max(final assigned bits, s). Components therefore stop at their final precision; an INT2 component passes through 16, 8 and 4 first. Stage 2 is the final mixed-precision model, not a claim that every component is INT2.

| Stage | Representation | INT2 / INT4 / INT8 / BF16 components | Full accuracy (%) | Change from previous (pp) | Change from original (pp) | Samples |
|---|---|---|---:|---:|---:|---:|
| original_dense_bf16 | dense | 0 / 0 / 0 / 276480 | 73.67 | +0.00 | +0.00 | 1838 |
| precision_16 | svd | 0 / 0 / 0 / 276480 | 73.34 | -0.33 | -0.33 | 1838 |
| precision_8 | svd | 0 / 0 / 276472 / 8 | 74.32 | +0.98 | +0.65 | 1838 |
| precision_4 | svd | 0 / 275098 / 1374 / 8 | 72.91 | -1.41 | -0.76 | 1838 |
| precision_2 | svd | 132576 / 142522 / 1374 / 8 | 49.89 | -23.01 | -23.78 | 1838 |

![Precision-stage accuracy and changes](precision_stage_scores.png)

CSV/JSON: stage_scores.csv/json. operation_scores.csv is a compatibility copy with the same stage schema. stage_precision_counts.csv records per-layer/per-projection counts. Each completed stage saves its own predictions. Only final stage 2 must meet the dense-INT4 byte budget. Intermediate stages can use more bytes.

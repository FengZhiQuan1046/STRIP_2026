# Accuracy after each precision conversion

V12 progressive projection evaluation | blue o-line curves | progressive_operation_scores_v2_20261215_045139

Each score evaluates the full official split. It is cumulative and is used only for reporting.

| Step | Layer | Projection | INT2 / INT4 / INT8 / BF16 components | Accuracy (%) | Change (pp) |
|---:|---:|---|---|---:|---:|
| 0 | -1 | original_bf16 | 0 / 0 / 0 / 0 | 86.60 | +0.00 |
| 1 | 0 | gate_proj | 1107 / 1294 / 159 / 0 | 86.77 | +0.17 |
| 2 | 0 | up_proj | 1087 / 1374 / 99 / 0 | 86.52 | -0.26 |
| 3 | 0 | down_proj | 1933 / 624 / 3 / 0 | 85.58 | -0.94 |
| 4 | 1 | gate_proj | 722 / 1624 / 211 / 3 | 85.84 | +0.26 |
| 5 | 1 | up_proj | 826 / 1711 / 23 / 0 | 85.92 | +0.09 |
| 6 | 1 | down_proj | 2549 / 8 / 3 / 0 | 84.98 | -0.94 |
| 7 | 2 | gate_proj | 959 / 1494 / 104 / 3 | 78.33 | -6.66 |
| 8 | 2 | up_proj | 518 / 1940 / 102 / 0 | 77.56 | -0.77 |
| 9 | 2 | down_proj | 2558 / 2 / 0 / 0 | 79.18 | +1.62 |
| 10 | 3 | gate_proj | 620 / 1760 / 176 / 4 | 77.47 | -1.71 |
| 11 | 3 | up_proj | 863 / 1666 / 31 / 0 | 76.79 | -0.68 |
| 12 | 3 | down_proj | 2559 / 1 / 0 / 0 | 77.73 | +0.94 |
| 13 | 4 | gate_proj | 239 / 2191 / 129 / 1 | 80.12 | +2.39 |
| 14 | 4 | up_proj | 1089 / 1462 / 9 / 0 | 78.50 | -1.62 |
| 15 | 4 | down_proj | 2559 / 1 / 0 / 0 | 77.13 | -1.37 |
| 16 | 5 | gate_proj | 369 / 2125 / 65 / 1 | 76.79 | -0.34 |
| 17 | 5 | up_proj | 839 / 1718 / 3 / 0 | 75.60 | -1.19 |
| 18 | 5 | down_proj | 2541 / 18 / 1 / 0 | 69.88 | -5.72 |
| 19 | 6 | gate_proj | 1694 / 849 / 17 / 0 | 69.37 | -0.51 |
| 20 | 6 | up_proj | 2139 / 420 / 1 / 0 | 62.03 | -7.34 |
| 21 | 6 | down_proj | 632 / 1516 / 412 / 0 | 27.05 | -34.98 |
| 22 | 7 | gate_proj | 372 / 2150 / 36 / 2 | 26.96 | -0.09 |
| 23 | 7 | up_proj | 769 / 1789 / 2 / 0 | 26.62 | -0.34 |
| 24 | 7 | down_proj | 2552 / 8 / 0 / 0 | 25.94 | -0.68 |
| 25 | 8 | gate_proj | 513 / 2033 / 14 / 0 | 25.77 | -0.17 |
| 26 | 8 | up_proj | 587 / 1971 / 2 / 0 | 24.83 | -0.94 |
| 27 | 8 | down_proj | 2537 / 23 / 0 / 0 | 24.15 | -0.68 |
| 28 | 9 | gate_proj | 448 / 2091 / 20 / 1 | 24.15 | +0.00 |
| 29 | 9 | up_proj | 656 / 1902 / 2 / 0 | 24.06 | -0.09 |

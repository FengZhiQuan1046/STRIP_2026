# Accuracy after each precision conversion

V12 progressive projection evaluation | blue o-line curves | progressive_operation_scores_v2_20261215_045139

Each score evaluates the full official split. It is cumulative and is used only for reporting.

| Step | Layer | Projection | INT2 / INT4 / INT8 / BF16 components | Accuracy (%) | Change (pp) |
|---:|---:|---|---|---:|---:|
| 0 | -1 | original_bf16 | 0 / 0 / 0 / 0 | 86.60 | +0.00 |
| 1 | 0 | gate_proj | 820 / 1681 / 59 / 0 | 86.26 | -0.34 |
| 2 | 0 | up_proj | 797 / 1747 / 16 / 0 | 86.18 | -0.09 |
| 3 | 0 | down_proj | 2140 / 419 / 1 / 0 | 85.75 | -0.43 |
| 4 | 1 | gate_proj | 618 / 1841 / 100 / 1 | 85.75 | +0.00 |
| 5 | 1 | up_proj | 662 / 1892 / 6 / 0 | 85.84 | +0.09 |
| 6 | 1 | down_proj | 2547 / 11 / 2 / 0 | 84.56 | -1.28 |
| 7 | 2 | gate_proj | 721 / 1797 / 41 / 1 | 85.07 | +0.51 |
| 8 | 2 | up_proj | 466 / 2068 / 26 / 0 | 84.04 | -1.02 |
| 9 | 2 | down_proj | 2558 / 2 / 0 / 0 | 83.79 | -0.26 |
| 10 | 3 | gate_proj | 587 / 1902 / 71 / 0 | 84.04 | +0.26 |
| 11 | 3 | up_proj | 632 / 1913 / 15 / 0 | 84.47 | +0.43 |
| 12 | 3 | down_proj | 2558 / 2 / 0 / 0 | 84.39 | -0.09 |
| 13 | 4 | gate_proj | 376 / 2124 / 60 / 0 | 84.81 | +0.43 |
| 14 | 4 | up_proj | 799 / 1757 / 4 / 0 | 85.15 | +0.34 |
| 15 | 4 | down_proj | 2558 / 2 / 0 / 0 | 82.59 | -2.56 |
| 16 | 5 | gate_proj | 451 / 2079 / 29 / 1 | 83.19 | +0.60 |
| 17 | 5 | up_proj | 663 / 1897 / 0 / 0 | 82.51 | -0.68 |
| 18 | 5 | down_proj | 2557 / 2 / 1 / 0 | 78.75 | -3.75 |
| 19 | 6 | gate_proj | 1926 / 625 / 9 / 0 | 77.47 | -1.28 |
| 20 | 6 | up_proj | 2110 / 450 / 0 / 0 | 71.93 | -5.55 |
| 21 | 6 | down_proj | 21 / 2322 / 217 / 0 | 71.93 | +0.00 |
| 22 | 7 | gate_proj | 603 / 1944 / 13 / 0 | 70.65 | -1.28 |
| 23 | 7 | up_proj | 470 / 2090 / 0 / 0 | 70.05 | -0.60 |
| 24 | 7 | down_proj | 2558 / 2 / 0 / 0 | 63.82 | -6.23 |
| 25 | 8 | gate_proj | 499 / 2058 / 3 / 0 | 62.97 | -0.85 |
| 26 | 8 | up_proj | 572 / 1988 / 0 / 0 | 61.95 | -1.02 |
| 27 | 8 | down_proj | 2540 / 20 / 0 / 0 | 53.16 | -8.79 |
| 28 | 9 | gate_proj | 471 / 2082 / 7 / 0 | 52.47 | -0.68 |
| 29 | 9 | up_proj | 604 / 1955 / 1 / 0 | 52.05 | -0.43 |

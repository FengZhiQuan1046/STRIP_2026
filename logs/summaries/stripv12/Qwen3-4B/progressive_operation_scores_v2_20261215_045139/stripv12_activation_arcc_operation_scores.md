# Accuracy after each precision conversion

V12 progressive projection evaluation | blue o-line curves | progressive_operation_scores_v2_20261215_045139

Each score evaluates the full official split. It is cumulative and is used only for reporting.

| Step | Layer | Projection | INT2 / INT4 / INT8 / BF16 components | Accuracy (%) | Change (pp) |
|---:|---:|---|---|---:|---:|
| 0 | -1 | original_bf16 | 0 / 0 / 0 / 0 | 86.60 | +0.00 |
| 1 | 0 | gate_proj | 1102 / 1301 / 157 / 0 | 86.52 | -0.09 |
| 2 | 0 | up_proj | 1083 / 1365 / 112 / 0 | 86.52 | +0.00 |
| 3 | 0 | down_proj | 1964 / 593 / 3 / 0 | 86.26 | -0.26 |
| 4 | 1 | gate_proj | 714 / 1631 / 211 / 4 | 86.01 | -0.26 |
| 5 | 1 | up_proj | 838 / 1701 / 21 / 0 | 86.60 | +0.60 |
| 6 | 1 | down_proj | 2546 / 11 / 3 / 0 | 84.90 | -1.71 |
| 7 | 2 | gate_proj | 955 / 1498 / 104 / 3 | 79.44 | -5.46 |
| 8 | 2 | up_proj | 520 / 1939 / 101 / 0 | 75.34 | -4.10 |
| 9 | 2 | down_proj | 2558 / 2 / 0 / 0 | 76.62 | +1.28 |
| 10 | 3 | gate_proj | 614 / 1763 / 179 / 4 | 74.57 | -2.05 |
| 11 | 3 | up_proj | 877 / 1651 / 32 / 0 | 72.27 | -2.30 |
| 12 | 3 | down_proj | 2559 / 1 / 0 / 0 | 77.90 | +5.63 |
| 13 | 4 | gate_proj | 232 / 2196 / 131 / 1 | 78.41 | +0.51 |
| 14 | 4 | up_proj | 1100 / 1452 / 8 / 0 | 78.75 | +0.34 |
| 15 | 4 | down_proj | 2559 / 0 / 1 / 0 | 75.00 | -3.75 |
| 16 | 5 | gate_proj | 363 / 2130 / 66 / 1 | 73.04 | -1.96 |
| 17 | 5 | up_proj | 845 / 1712 / 3 / 0 | 73.38 | +0.34 |
| 18 | 5 | down_proj | 2543 / 16 / 1 / 0 | 69.62 | -3.75 |
| 19 | 6 | gate_proj | 1671 / 871 / 18 / 0 | 67.83 | -1.79 |
| 20 | 6 | up_proj | 2126 / 433 / 1 / 0 | 60.15 | -7.68 |
| 21 | 6 | down_proj | 648 / 1511 / 401 / 0 | 28.07 | -32.08 |
| 22 | 7 | gate_proj | 379 / 2136 / 43 / 2 | 26.37 | -1.71 |
| 23 | 7 | up_proj | 778 / 1780 / 2 / 0 | 26.54 | +0.17 |
| 24 | 7 | down_proj | 2550 / 10 / 0 / 0 | 24.57 | -1.96 |
| 25 | 8 | gate_proj | 510 / 2037 / 13 / 0 | 24.83 | +0.26 |
| 26 | 8 | up_proj | 593 / 1965 / 2 / 0 | 25.43 | +0.60 |
| 27 | 8 | down_proj | 2532 / 28 / 0 / 0 | 22.53 | -2.90 |
| 28 | 9 | gate_proj | 446 / 2092 / 21 / 1 | 22.87 | +0.34 |
| 29 | 9 | up_proj | 659 / 1899 / 2 / 0 | 22.78 | -0.09 |

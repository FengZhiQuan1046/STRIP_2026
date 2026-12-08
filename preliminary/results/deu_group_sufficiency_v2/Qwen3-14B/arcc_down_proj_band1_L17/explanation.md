# Conditional group sufficiency and necessity

Motif: `arcc_down_proj_band1_L17`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(16, 'down_proj', 0), (16, 'up_proj', 2)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.1826 | 0.1748 | 0.8877 | [0.16666284461756303, 0.20177116686959579] |
| original_graph | 4 | 0.0740 | 0.0776 | 0.8731 | [0.06452383589929776, 0.09208189783291817] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.8851 | [0.0, 0.0] |
| best_single | 1 | 0.2265 | 0.2918 | 0.8151 | [0.2622088475942988, 0.32449374305617373] |
| singleton_ranking_same_k | 2 | 0.0483 | 0.1249 | 0.9542 | [0.11383802865298838, 0.13609721042389805] |
| greedy_same_k | 2 | 0.1826 | 0.1748 | 0.8877 | [0.16666284461756303, 0.20177116686959579] |
| unrestricted_same_k | 2 | 0.1826 | 0.1748 | 0.8877 | [0.16666284461756303, 0.20177116686959579] |
| random_same_k_0 | 2 | 1.0542 | 1.0331 | 0.1798 | [1.0433998561908493, 1.0627891317725875] |
| random_same_k_1 | 2 | 0.0483 | 0.1249 | 0.9542 | [0.11383802865298838, 0.13609721042389805] |
| random_same_k_2 | 2 | 0.8832 | 0.9926 | 0.3988 | [0.9787812276712732, 1.0063548916938831] |
| random_same_k_3 | 2 | 0.8832 | 0.9926 | 0.3988 | [0.9787812276712732, 1.0063548916938831] |
| random_same_k_4 | 2 | 0.0483 | 0.1249 | 0.9542 | [0.11383802865298838, 0.13609721042389805] |
| validation_best_random_same_k | 2 | 0.0483 | 0.1249 | 0.9542 | [0.11383802865298838, 0.13609721042389805] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.29176127168777755, [0.2622088475942988, 0.32449374305617373]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.2265404861471015, [0.20167124410685827, 0.2554315482508654]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
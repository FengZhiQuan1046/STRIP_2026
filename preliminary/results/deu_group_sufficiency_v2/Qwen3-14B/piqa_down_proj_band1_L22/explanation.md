# Conditional group sufficiency and necessity

Motif: `piqa_down_proj_band1_L22`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(21, 'down_proj', 0), (21, 'up_proj', 9)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.1315 | 0.1548 | 1.0722 | [0.12679919644338306, 0.18277959852579753] |
| original_graph | 4 | 0.1217 | 0.1306 | 1.2322 | [0.09772679744302784, 0.16682877753338662] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.1438 | [0.0, 0.0] |
| best_single | 1 | 0.2173 | 0.2364 | 0.8289 | [0.19615406681871503, 0.2741205644451797] |
| singleton_ranking_same_k | 2 | 0.1767 | 0.1989 | 0.7009 | [0.16590377348589827, 0.23253326741821218] |
| greedy_same_k | 2 | 0.1315 | 0.1548 | 1.0722 | [0.12679919644338306, 0.18277959852579753] |
| unrestricted_same_k | 2 | 0.1315 | 0.1548 | 1.0722 | [0.12679919644338306, 0.18277959852579753] |
| random_same_k_0 | 2 | 0.9213 | 1.0442 | 0.3204 | [1.0219570025179034, 1.0687750396224565] |
| random_same_k_1 | 2 | 0.2635 | 0.2709 | 0.8712 | [0.24239089846105394, 0.29785371352332674] |
| random_same_k_2 | 2 | 0.8685 | 0.8556 | 0.4511 | [0.8341298976556603, 0.9050301900819552] |
| random_same_k_3 | 2 | 0.8685 | 0.8556 | 0.4511 | [0.8341298976556603, 0.9050301900819552] |
| random_same_k_4 | 2 | 0.2635 | 0.2709 | 0.8712 | [0.24239089846105394, 0.29785371352332674] |
| validation_best_random_same_k | 2 | 0.2635 | 0.2709 | 0.8712 | [0.24239089846105394, 0.29785371352332674] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.2364295995833122, [0.19615406681871503, 0.2741205644451797]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.21732141538159316, [0.17978010680693282, 0.2530954355012441]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
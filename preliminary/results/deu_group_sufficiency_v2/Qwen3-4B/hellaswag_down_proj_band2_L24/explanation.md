# Conditional group sufficiency and necessity

Motif: `hellaswag_down_proj_band2_L24`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(23, 'up_proj', 1), (23, 'up_proj', 3), (23, 'up_proj', 2), (23, 'down_proj', 1)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3641 | 0.2860 | 0.3718 | [0.31453486041035833, 0.4206234054452844] |
| original_graph | 4 | 0.3641 | 0.2860 | 0.3718 | [0.31453486041035833, 0.4206234054452844] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.4740 | [0.0, 0.0] |
| best_single | 1 | 0.6799 | 0.6894 | 0.1886 | [0.6327344664742051, 0.7619281825424771] |
| singleton_ranking_same_k | 4 | 0.3641 | 0.2860 | 0.3718 | [0.31453486041035833, 0.4206234054452844] |
| greedy_same_k | 4 | 0.1736 | 0.1487 | 0.4795 | [0.13266898482948447, 0.21804217365754774] |
| unrestricted_same_k | 4 | 0.1736 | 0.1487 | 0.4795 | [0.13266898482948447, 0.21804217365754774] |
| random_same_k_0 | 4 | 0.7505 | 0.8423 | 0.4521 | [0.7590404071823766, 0.9214497245587131] |
| random_same_k_1 | 4 | 0.1736 | 0.1487 | 0.4795 | [0.13266898482948447, 0.21804217365754774] |
| random_same_k_2 | 4 | 0.4503 | 0.3948 | 0.4701 | [0.38971051953881825, 0.5167262997390653] |
| random_same_k_3 | 4 | 0.4503 | 0.3948 | 0.4701 | [0.38971051953881825, 0.5167262997390653] |
| random_same_k_4 | 4 | 0.1736 | 0.1487 | 0.4795 | [0.13266898482948447, 0.21804217365754774] |
| validation_best_random_same_k | 4 | 0.1736 | 0.1487 | 0.4795 | [0.13266898482948447, 0.21804217365754774] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.35979763233625206, [0.2886597344566172, 0.3799377702697808]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.27289638610653133, [0.22758923344190554, 0.318726815747257]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
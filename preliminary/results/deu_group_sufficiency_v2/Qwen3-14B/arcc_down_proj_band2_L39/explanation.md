# Conditional group sufficiency and necessity

Motif: `arcc_down_proj_band2_L39`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(38, 'up_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 1 | 0.2036 | 0.1424 | 0.5731 | [0.18796661529737188, 0.22098701040180385] |
| original_graph | 4 | 0.0361 | 0.0478 | 0.6128 | [0.04071327639572259, 0.05449381431704915] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6149 | [0.0, 0.0] |
| best_single | 1 | 0.2036 | 0.1424 | 0.5731 | [0.18796661529737188, 0.22098701040180385] |
| singleton_ranking_same_k | 1 | 0.2036 | 0.1424 | 0.5731 | [0.18796661529737188, 0.22098701040180385] |
| greedy_same_k | 1 | 0.2036 | 0.1424 | 0.5731 | [0.18796661529737188, 0.22098701040180385] |
| unrestricted_same_k | 1 | 0.2036 | 0.1424 | 0.5731 | [0.18796661529737188, 0.22098701040180385] |
| random_same_k_0 | 1 | 1.0107 | 1.0159 | 0.0555 | [1.0127295178865823, 1.019267754265698] |
| random_same_k_1 | 1 | 0.2036 | 0.1424 | 0.5731 | [0.18796661529737188, 0.22098701040180385] |
| random_same_k_2 | 1 | 0.9267 | 0.9031 | 0.1801 | [0.913107576821925, 0.9411536710885442] |
| random_same_k_3 | 1 | 0.9267 | 0.9031 | 0.1801 | [0.913107576821925, 0.9411536710885442] |
| random_same_k_4 | 1 | 0.2036 | 0.1424 | 0.5731 | [0.18796661529737188, 0.22098701040180385] |
| validation_best_random_same_k | 1 | 0.2036 | 0.1424 | 0.5731 | [0.18796661529737188, 0.22098701040180385] |

## Minimality audit

Proper nonempty subsets checked: 0
Smallest proper-subset joint error, with interval: None, None
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: None, None
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
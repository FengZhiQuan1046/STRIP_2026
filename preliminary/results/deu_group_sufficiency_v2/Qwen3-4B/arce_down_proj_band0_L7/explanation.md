# Conditional group sufficiency and necessity

Motif: `arce_down_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 0), (6, 'down_proj', 5), (6, 'down_proj', 10), (6, 'down_proj', 68)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1253 | 0.0635 | 2.8478 | [0.11264910362049234, 0.14055156627484408] |
| original_graph | 4 | 0.1253 | 0.0635 | 2.8478 | [0.11264910362049234, 0.14055156627484408] |
| all_pool | 6 | 0.0000 | 0.0000 | 3.0312 | [0.0, 0.0] |
| best_single | 1 | 0.7205 | 0.3726 | 1.7152 | [0.6875903411360609, 0.7553886641835529] |
| singleton_ranking_same_k | 4 | 0.5436 | 0.5037 | 3.2692 | [0.5105594172423594, 0.6265831182870524] |
| greedy_same_k | 4 | 0.1253 | 0.0635 | 2.8478 | [0.11264910362049234, 0.14055156627484408] |
| unrestricted_same_k | 4 | 0.1253 | 0.0635 | 2.8478 | [0.11264910362049234, 0.14055156627484408] |
| random_same_k_0 | 4 | 0.9191 | 0.5991 | 1.3275 | [0.825889214774023, 1.0314895520788394] |
| random_same_k_1 | 4 | 0.2061 | 0.1214 | 2.2972 | [0.1800450766631523, 0.23340064950237918] |
| random_same_k_2 | 4 | 0.6423 | 0.3001 | 1.5017 | [0.5740454581331129, 0.7259333564289235] |
| random_same_k_3 | 4 | 0.6423 | 0.3001 | 1.5017 | [0.5740454581331129, 0.7259333564289235] |
| random_same_k_4 | 4 | 0.2061 | 0.1214 | 2.2972 | [0.1800450766631523, 0.23340064950237918] |
| validation_best_random_same_k | 4 | 0.2061 | 0.1214 | 2.2972 | [0.1800450766631523, 0.23340064950237918] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.255154094036322, [0.21926323782295418, 0.2936616397914841]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.255154094036322, [0.21926323782295418, 0.2936616397914841]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
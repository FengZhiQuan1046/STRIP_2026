# Conditional group sufficiency and necessity

Motif: `winogrande_up_proj_band1_L20`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(19, 'down_proj', 0), (19, 'up_proj', 8), (19, 'up_proj', 0), (19, 'up_proj', 17)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3665 | 0.1751 | 0.3761 | [0.3152715202823216, 0.4322957182012786] |
| original_graph | 4 | 0.3665 | 0.1751 | 0.3761 | [0.3152715202823216, 0.4322957182012786] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.2839 | [0.0, 0.0] |
| best_single | 1 | 0.8791 | 0.9299 | 0.0833 | [0.9038577174866448, 0.9555978546884759] |
| singleton_ranking_same_k | 4 | 0.9101 | 1.4113 | 0.1972 | [1.328133125362342, 1.5192651446480427] |
| greedy_same_k | 4 | 0.9101 | 1.4113 | 0.1972 | [1.328133125362342, 1.5192651446480427] |
| unrestricted_same_k | 4 | 0.1866 | 0.1944 | 0.3239 | [0.16509677868116562, 0.22399226608581807] |
| random_same_k_0 | 4 | 0.9101 | 1.4113 | 0.1972 | [1.328133125362342, 1.5192651446480427] |
| random_same_k_1 | 4 | 0.1866 | 0.1944 | 0.3239 | [0.16509677868116562, 0.22399226608581807] |
| random_same_k_2 | 4 | 3.2443 | 1.0952 | 0.6713 | [3.01359615154867, 3.546806732762507] |
| random_same_k_3 | 4 | 3.2443 | 1.0952 | 0.6713 | [3.01359615154867, 3.546806732762507] |
| random_same_k_4 | 4 | 0.1866 | 0.1944 | 0.3239 | [0.16509677868116562, 0.22399226608581807] |
| validation_best_random_same_k | 4 | 0.1866 | 0.1944 | 0.3239 | [0.16509677868116562, 0.22399226608581807] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.4027309766347, [0.33570082596549317, 0.48314486183314015]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.18987058436805043, [0.16024118973097803, 0.21272981098934346]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `boolq_up_proj_band2_L24`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(23, 'down_proj', 6), (23, 'down_proj', 0), (23, 'up_proj', 1), (23, 'up_proj', 4)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.2301 | 0.2504 | 0.2030 | [0.2125993958248636, 0.3007004637060765] |
| original_graph | 4 | 0.2301 | 0.2504 | 0.2030 | [0.2125993958248636, 0.3007004637060765] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.2025 | [0.0, 0.0] |
| best_single | 1 | 0.8183 | 0.7648 | 0.2128 | [0.7495055039695583, 0.8836355008381717] |
| singleton_ranking_same_k | 4 | 1.1071 | 0.7639 | 0.2467 | [0.9768664014494267, 1.2433571170625248] |
| greedy_same_k | 4 | 0.4007 | 0.2859 | 0.5660 | [0.33955270771689666, 0.47741190487343815] |
| unrestricted_same_k | 4 | 0.2301 | 0.2504 | 0.2030 | [0.2125993958248636, 0.3007004637060765] |
| random_same_k_0 | 4 | 0.8462 | 0.7585 | 0.4067 | [0.7812327528608106, 0.9173802738439608] |
| random_same_k_1 | 4 | 0.6064 | 0.7594 | 0.5139 | [0.6681899977120144, 0.8664711324363907] |
| random_same_k_2 | 4 | 0.8372 | 0.9572 | 0.1172 | [0.8651231895855602, 1.062996002219503] |
| random_same_k_3 | 4 | 0.8372 | 0.9572 | 0.1172 | [0.8651231895855602, 1.062996002219503] |
| random_same_k_4 | 4 | 0.6064 | 0.7594 | 0.5139 | [0.6681899977120144, 0.8664711324363907] |
| validation_best_random_same_k | 4 | 0.8462 | 0.7585 | 0.4067 | [0.7812327528608106, 0.9173802738439608] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.4191801852686771, [0.3520006785258988, 0.48451722831076993]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.4191801852686771, [0.3520006785258988, 0.48451722831076993]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
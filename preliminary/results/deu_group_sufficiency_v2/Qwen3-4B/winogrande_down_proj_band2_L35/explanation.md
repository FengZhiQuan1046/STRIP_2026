# Conditional group sufficiency and necessity

Motif: `winogrande_down_proj_band2_L35`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(34, 'up_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 1 | 0.1269 | 0.1342 | 0.3799 | [0.11809332862129036, 0.15267516867265807] |
| original_graph | 4 | 0.0248 | 0.0146 | 0.4170 | [0.02009727836469851, 0.029212444343233945] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.4174 | [0.0, 0.0] |
| best_single | 1 | 0.1269 | 0.1342 | 0.3799 | [0.11809332862129036, 0.15267516867265807] |
| singleton_ranking_same_k | 1 | 0.1269 | 0.1342 | 0.3799 | [0.11809332862129036, 0.15267516867265807] |
| greedy_same_k | 1 | 0.1269 | 0.1342 | 0.3799 | [0.11809332862129036, 0.15267516867265807] |
| unrestricted_same_k | 1 | 0.1269 | 0.1342 | 0.3799 | [0.11809332862129036, 0.15267516867265807] |
| random_same_k_0 | 1 | 1.0015 | 0.9935 | 0.0193 | [0.9987452663746719, 1.00410602520196] |
| random_same_k_1 | 1 | 0.1269 | 0.1342 | 0.3799 | [0.11809332862129036, 0.15267516867265807] |
| random_same_k_2 | 1 | 0.9412 | 0.9425 | 0.2010 | [0.930902419672692, 0.9577743546475175] |
| random_same_k_3 | 1 | 0.9412 | 0.9425 | 0.2010 | [0.930902419672692, 0.9577743546475175] |
| random_same_k_4 | 1 | 0.1269 | 0.1342 | 0.3799 | [0.11809332862129036, 0.15267516867265807] |
| validation_best_random_same_k | 1 | 0.1269 | 0.1342 | 0.3799 | [0.11809332862129036, 0.15267516867265807] |

## Minimality audit

Proper nonempty subsets checked: 0
Smallest proper-subset joint error, with interval: None, None
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: None, None
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `arcc_up_proj_band1_L23`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(22, 'up_proj', 5), (22, 'up_proj', 9), (22, 'up_proj', 0), (22, 'down_proj', 7)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1192 | 0.1194 | 0.6823 | [0.10211693160349798, 0.13852655106987627] |
| original_graph | 4 | 0.1192 | 0.1194 | 0.6823 | [0.10211693160349798, 0.13852655106987627] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6131 | [0.0, 0.0] |
| best_single | 1 | 0.3860 | 0.3282 | 0.1381 | [0.36073392962424505, 0.41023261978961845] |
| singleton_ranking_same_k | 4 | 0.4505 | 0.4546 | 0.4498 | [0.427072037620602, 0.48553085086290765] |
| greedy_same_k | 4 | 0.3151 | 0.2723 | 0.2429 | [0.28297671380560224, 0.34202493463776923] |
| unrestricted_same_k | 4 | 0.1192 | 0.1194 | 0.6823 | [0.10211693160349798, 0.13852655106987627] |
| random_same_k_0 | 4 | 1.1565 | 1.1207 | 0.3273 | [1.1241740651495449, 1.186569580769592] |
| random_same_k_1 | 4 | 0.2868 | 0.2431 | 0.6235 | [0.25988346225186193, 0.3140574875089992] |
| random_same_k_2 | 4 | 0.8550 | 0.8263 | 0.6318 | [0.8196835829770763, 0.8949054434863528] |
| random_same_k_3 | 4 | 0.8550 | 0.8263 | 0.6318 | [0.8196835829770763, 0.8949054434863528] |
| random_same_k_4 | 4 | 0.2868 | 0.2431 | 0.6235 | [0.25988346225186193, 0.3140574875089992] |
| validation_best_random_same_k | 4 | 0.2868 | 0.2431 | 0.6235 | [0.25988346225186193, 0.3140574875089992] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.30060732129641876, [0.27703883734336177, 0.31378518116536724]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.2994041872175735, [0.2767350088301014, 0.31161895164699127]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
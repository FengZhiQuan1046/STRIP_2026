# Conditional group sufficiency and necessity

Motif: `arcc_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 22), (6, 'down_proj', 14), (6, 'down_proj', 16), (6, 'down_proj', 9)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.5933 | 0.3999 | 0.5061 | [0.5475724628659859, 0.6424963924546159] |
| original_graph | 4 | 0.5933 | 0.3999 | 0.5061 | [0.5475724628659859, 0.6424963924546159] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6438 | [0.0, 0.0] |
| best_single | 1 | 1.0535 | 0.9015 | 0.3933 | [0.9905848989302285, 1.123474563599255] |
| singleton_ranking_same_k | 4 | 1.2523 | 0.6660 | 0.4529 | [1.1599768582619305, 1.3512461875228265] |
| greedy_same_k | 4 | 1.2523 | 0.6660 | 0.4529 | [1.1599768582619305, 1.3512461875228265] |
| unrestricted_same_k | 4 | 0.5933 | 0.3999 | 0.5061 | [0.5475724628659859, 0.6424963924546159] |
| random_same_k_0 | 4 | 1.6322 | 1.4503 | 0.5879 | [1.5012405928294923, 1.7679412587471421] |
| random_same_k_1 | 4 | 1.0474 | 0.6975 | 0.7126 | [0.9695879202093441, 1.1304202618161943] |
| random_same_k_2 | 4 | 1.2588 | 0.7676 | 0.6761 | [1.1664982066849896, 1.362932684396346] |
| random_same_k_3 | 4 | 1.2588 | 0.7676 | 0.6761 | [1.1664982066849896, 1.362932684396346] |
| random_same_k_4 | 4 | 1.0474 | 0.6975 | 0.7126 | [0.9695879202093441, 1.1304202618161943] |
| validation_best_random_same_k | 4 | 1.0474 | 0.6975 | 0.7126 | [0.9695879202093441, 1.1304202618161943] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.6779972027379847, [0.6049613533540956, 0.7307660349450636]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.2757772215210154, [0.22665252556941012, 0.32340597935361726]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
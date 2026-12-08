# Conditional group sufficiency and necessity

Motif: `arcc_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 1), (6, 'down_proj', 3), (6, 'down_proj', 0), (6, 'down_proj', 2)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.6033 | 1.5537 | 4.0833 | [1.4086752336344548, 1.7123531522331377] |
| original_graph | 4 | 0.6033 | 1.5537 | 4.0833 | [1.4086752336344548, 1.7123531522331377] |
| all_pool | 6 | 0.0000 | 0.0000 | 4.4483 | [0.0, 0.0] |
| best_single | 1 | 1.3680 | 1.0332 | 1.2095 | [1.2879267197450315, 1.450298954023878] |
| singleton_ranking_same_k | 4 | 2.5187 | 0.4718 | 4.7106 | [2.2349690156407545, 2.792140691060287] |
| greedy_same_k | 4 | 0.8402 | 1.3919 | 3.9331 | [1.2881591174270133, 1.5043761409525853] |
| unrestricted_same_k | 4 | 1.0377 | 0.9918 | 5.6470 | [0.9669921271289362, 1.1597596022341012] |
| random_same_k_0 | 4 | 2.2508 | 1.2649 | 5.4588 | [2.0828630035044853, 2.406028222262749] |
| random_same_k_1 | 4 | 0.9906 | 1.8379 | 3.9396 | [1.691716181337875, 1.991482205176561] |
| random_same_k_2 | 4 | 1.7712 | 0.7332 | 3.9231 | [1.592762329753519, 1.933537102693978] |
| random_same_k_3 | 4 | 1.7712 | 0.7332 | 3.9231 | [1.592762329753519, 1.933537102693978] |
| random_same_k_4 | 4 | 0.9906 | 1.8379 | 3.9396 | [1.691716181337875, 1.991482205176561] |
| validation_best_random_same_k | 4 | 1.7712 | 0.7332 | 3.9231 | [1.592762329753519, 1.933537102693978] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 1.3993021984375547, [1.2345165748288112, 1.566267045546732]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.8263515018194227, [0.7614995839119592, 0.8933765932528498]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
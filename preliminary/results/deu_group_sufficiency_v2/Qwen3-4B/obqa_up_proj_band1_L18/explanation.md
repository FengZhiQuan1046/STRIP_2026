# Conditional group sufficiency and necessity

Motif: `obqa_up_proj_band1_L18`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(17, 'down_proj', 0), (17, 'up_proj', 9), (17, 'up_proj', 12)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1182 | 0.1439 | 0.5787 | [0.12639147597377026, 0.1633431173217311] |
| original_graph | 4 | 0.1609 | 0.2121 | 0.5571 | [0.18964528040599574, 0.23897974271271277] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.5410 | [0.0, 0.0] |
| best_single | 1 | 0.3768 | 0.4948 | 0.5458 | [0.45693779759284425, 0.5390354437958014] |
| singleton_ranking_same_k | 3 | 0.2485 | 0.3622 | 0.5484 | [0.3303583560074213, 0.39897103735484374] |
| greedy_same_k | 3 | 0.1182 | 0.1439 | 0.5787 | [0.12639147597377026, 0.1633431173217311] |
| unrestricted_same_k | 3 | 0.1428 | 0.2062 | 0.4765 | [0.17965721504282708, 0.24057640896559018] |
| random_same_k_0 | 3 | 1.1268 | 1.0188 | 0.1966 | [1.0867845132323775, 1.168997529394551] |
| random_same_k_1 | 3 | 0.1182 | 0.1439 | 0.5787 | [0.12639147597377026, 0.1633431173217311] |
| random_same_k_2 | 3 | 1.0215 | 0.9301 | 0.1874 | [0.997671628711011, 1.0472661692942276] |
| random_same_k_3 | 3 | 0.3967 | 0.5334 | 0.5170 | [0.495084506364555, 0.5816779606862807] |
| random_same_k_4 | 3 | 0.1182 | 0.1439 | 0.5787 | [0.12639147597377026, 0.1633431173217311] |
| validation_best_random_same_k | 3 | 0.1182 | 0.1439 | 0.5787 | [0.12639147597377026, 0.1633431173217311] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.3088676362217384, [0.27524567093123836, 0.34109201930251154]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.24744804854708422, [0.21413300679529007, 0.27739144900899754]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
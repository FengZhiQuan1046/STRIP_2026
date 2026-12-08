# Conditional group sufficiency and necessity

Motif: `winogrande_down_proj_band1_L23`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(22, 'down_proj', 5), (22, 'up_proj', 0), (22, 'down_proj', 0), (22, 'up_proj', 14)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1435 | 0.2117 | 0.4559 | [0.17340242466699568, 0.25090745445220103] |
| original_graph | 4 | 0.1435 | 0.2117 | 0.4559 | [0.17340242466699568, 0.25090745445220103] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.4959 | [0.0, 0.0] |
| best_single | 1 | 0.4852 | 0.6483 | 0.4053 | [0.609691739900804, 0.6861814217966627] |
| singleton_ranking_same_k | 4 | 0.4861 | 0.4250 | 0.7327 | [0.39323538083093557, 0.5863483114705551] |
| greedy_same_k | 4 | 0.2656 | 0.1978 | 0.6627 | [0.22027934605983787, 0.318113084853143] |
| unrestricted_same_k | 4 | 0.1435 | 0.2117 | 0.4559 | [0.17340242466699568, 0.25090745445220103] |
| random_same_k_0 | 4 | 0.6204 | 0.7095 | 0.5268 | [0.6589283230367082, 0.7635529906792611] |
| random_same_k_1 | 4 | 0.4003 | 0.5133 | 0.4788 | [0.4699802083991885, 0.5566393738361377] |
| random_same_k_2 | 4 | 0.6129 | 0.6117 | 0.6747 | [0.5496839927188439, 0.6922882154354447] |
| random_same_k_3 | 4 | 0.6129 | 0.6117 | 0.6747 | [0.5496839927188439, 0.6922882154354447] |
| random_same_k_4 | 4 | 0.4003 | 0.5133 | 0.4788 | [0.4699802083991885, 0.5566393738361377] |
| validation_best_random_same_k | 4 | 0.4003 | 0.5133 | 0.4788 | [0.4699802083991885, 0.5566393738361377] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.25485600948653153, [0.20946299312741362, 0.30602581781392213]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.2272749999304391, [0.17860295888462252, 0.28469886120970017]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
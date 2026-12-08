# Conditional group sufficiency and necessity

Motif: `winogrande_down_proj_band2_L37`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(36, 'up_proj', 0), (36, 'up_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.0980 | 0.1725 | 2.3631 | [0.16030315144028706, 0.18458566322799042] |
| original_graph | 4 | 0.0423 | 0.0263 | 2.3429 | [0.033466204261003316, 0.05171158003808716] |
| all_pool | 6 | 0.0000 | 0.0000 | 2.2913 | [0.0, 0.0] |
| best_single | 1 | 0.1857 | 0.2620 | 1.9710 | [0.24838170984499627, 0.2745842411694803] |
| singleton_ranking_same_k | 2 | 0.0817 | 0.0542 | 2.3537 | [0.06605660288320146, 0.09821960154829572] |
| greedy_same_k | 2 | 0.0980 | 0.1725 | 2.3631 | [0.16030315144028706, 0.18458566322799042] |
| unrestricted_same_k | 2 | 0.0980 | 0.1725 | 2.3631 | [0.16030315144028706, 0.18458566322799042] |
| random_same_k_0 | 2 | 0.8804 | 0.9150 | 0.4611 | [0.9061134701483046, 0.9239252968725393] |
| random_same_k_1 | 2 | 0.2726 | 0.3525 | 1.6588 | [0.3395717788320255, 0.36462170817376016] |
| random_same_k_2 | 2 | 0.6642 | 0.7112 | 0.7913 | [0.6991033061056979, 0.723216335383091] |
| random_same_k_3 | 2 | 0.6642 | 0.7112 | 0.7913 | [0.6991033061056979, 0.723216335383091] |
| random_same_k_4 | 2 | 0.2726 | 0.3525 | 1.6588 | [0.3395717788320255, 0.36462170817376016] |
| validation_best_random_same_k | 2 | 0.2726 | 0.3525 | 1.6588 | [0.3395717788320255, 0.36462170817376016] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.2620318976226198, [0.24838170984499627, 0.2745842411694803]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.18572161760627728, [0.1720609724299577, 0.19847049901460032]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `obqa_up_proj_band2_L35`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(34, 'up_proj', 0), (34, 'up_proj', 13), (34, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1409 | 0.1470 | 0.9919 | [0.12202572967072249, 0.20050394975045013] |
| original_graph | 4 | 0.0406 | 0.0932 | 0.9653 | [0.04954625636334849, 0.14384126586043403] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.9737 | [0.0, 0.0] |
| best_single | 1 | 0.2081 | 0.2787 | 0.9628 | [0.21137959420645563, 0.383599994337882] |
| singleton_ranking_same_k | 3 | 0.3469 | 0.4473 | 1.0306 | [0.3732646368184081, 0.5658725254192183] |
| greedy_same_k | 3 | 0.1409 | 0.1470 | 0.9919 | [0.12202572967072249, 0.20050394975045013] |
| unrestricted_same_k | 3 | 0.1409 | 0.1470 | 0.9919 | [0.12202572967072249, 0.20050394975045013] |
| random_same_k_0 | 3 | 1.1208 | 1.0120 | 0.1173 | [1.0995157749499809, 1.1417993630040009] |
| random_same_k_1 | 3 | 0.1937 | 0.2148 | 0.9021 | [0.1921523530285965, 0.24156308002641225] |
| random_same_k_2 | 3 | 0.9230 | 0.8369 | 0.1645 | [0.9027874672228773, 0.9523849568478484] |
| random_same_k_3 | 3 | 0.3469 | 0.4473 | 1.0306 | [0.3732646368184081, 0.5658725254192183] |
| random_same_k_4 | 3 | 0.1937 | 0.2148 | 0.9021 | [0.1921523530285965, 0.24156308002641225] |
| validation_best_random_same_k | 3 | 0.1937 | 0.2148 | 0.9021 | [0.1921523530285965, 0.24156308002641225] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.20457104447601707, [0.18698117622419683, 0.23044133260023286]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.20457104447601707, [0.1654097788185116, 0.2279928307690426]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
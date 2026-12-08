# Conditional group sufficiency and necessity

Motif: `boolq_down_proj_band2_L35`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(34, 'up_proj', 0), (34, 'down_proj', 2), (34, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1423 | 0.1634 | 1.1602 | [0.1394986891509965, 0.1904503093506405] |
| original_graph | 4 | 0.0099 | 0.0217 | 1.1896 | [0.017266807902119576, 0.02520599847918386] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.1885 | [0.0, 0.0] |
| best_single | 1 | 0.4204 | 0.2291 | 1.3657 | [0.3793493472490949, 0.46195965687869767] |
| singleton_ranking_same_k | 3 | 0.3047 | 0.2624 | 1.4016 | [0.2736711419766302, 0.3384306249710293] |
| greedy_same_k | 3 | 0.1423 | 0.1634 | 1.1602 | [0.1394986891509965, 0.1904503093506405] |
| unrestricted_same_k | 3 | 0.1423 | 0.1634 | 1.1602 | [0.1394986891509965, 0.1904503093506405] |
| random_same_k_0 | 3 | 0.8972 | 0.8713 | 0.1542 | [0.8761679323648687, 0.9164506133066734] |
| random_same_k_1 | 3 | 0.1642 | 0.1219 | 1.2637 | [0.14645982562567122, 0.1812664415673634] |
| random_same_k_2 | 3 | 0.9765 | 0.7411 | 0.2583 | [0.9562858768562952, 0.9959869742165754] |
| random_same_k_3 | 3 | 0.2571 | 0.2095 | 1.3261 | [0.22704801781540254, 0.28910287083269043] |
| random_same_k_4 | 3 | 0.1642 | 0.1219 | 1.2637 | [0.14645982562567122, 0.1812664415673634] |
| validation_best_random_same_k | 3 | 0.1642 | 0.1219 | 1.2637 | [0.14645982562567122, 0.1812664415673634] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.2531636323637831, [0.22322131694617822, 0.2817412661383793]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.2531636323637831, [0.22252737775062187, 0.2817412661383793]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
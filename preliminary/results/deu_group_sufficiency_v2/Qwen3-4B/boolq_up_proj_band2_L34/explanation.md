# Conditional group sufficiency and necessity

Motif: `boolq_up_proj_band2_L34`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(33, 'down_proj', 2514), (33, 'down_proj', 2511), (33, 'down_proj', 0), (33, 'up_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0572 | 0.0658 | 0.5249 | [0.05636283770476374, 0.07779107116174831] |
| original_graph | 4 | 0.0572 | 0.0658 | 0.5249 | [0.05636283770476374, 0.07779107116174831] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.5227 | [0.0, 0.0] |
| best_single | 1 | 0.7866 | 0.9052 | 0.1198 | [0.6644359092229326, 1.2354814537653007] |
| singleton_ranking_same_k | 4 | 0.7321 | 0.8839 | 0.1210 | [0.6813721191588276, 1.186520271738044] |
| greedy_same_k | 4 | 0.7321 | 0.8839 | 0.1210 | [0.6813721191588276, 1.186520271738044] |
| unrestricted_same_k | 4 | 0.0572 | 0.0658 | 0.5249 | [0.05636283770476374, 0.07779107116174831] |
| random_same_k_0 | 4 | 1.0580 | 0.9593 | 0.4608 | [0.869551609831402, 1.3523728031081164] |
| random_same_k_1 | 4 | 0.7041 | 1.4499 | 0.1484 | [1.1891601170801605, 1.8942777738702843] |
| random_same_k_2 | 4 | 0.7671 | 0.5105 | 0.5193 | [0.5991337403438003, 1.025720135261663] |
| random_same_k_3 | 4 | 0.7671 | 0.5105 | 0.5193 | [0.5991337403438003, 1.025720135261663] |
| random_same_k_4 | 4 | 0.7041 | 1.4499 | 0.1484 | [1.1891601170801605, 1.8942777738702843] |
| validation_best_random_same_k | 4 | 0.7671 | 0.5105 | 0.5193 | [0.5991337403438003, 1.025720135261663] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.6420293994946854, [0.4953261915098306, 0.872551756680565]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.6420293994946854, [0.4866682735691385, 0.8433009640017938]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
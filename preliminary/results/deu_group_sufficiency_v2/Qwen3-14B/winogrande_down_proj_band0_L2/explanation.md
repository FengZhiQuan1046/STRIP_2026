# Conditional group sufficiency and necessity

Motif: `winogrande_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0), (1, 'up_proj', 1), (1, 'up_proj', 9)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.0861 | 0.0733 | 12.8999 | [0.08100629893841427, 0.09549430017260799] |
| original_graph | 4 | 0.0187 | 0.1362 | 13.4107 | [0.11840098786035569, 0.15333330327491035] |
| all_pool | 6 | 0.0000 | 0.0000 | 14.0459 | [0.0, 0.0] |
| best_single | 1 | 0.2280 | 0.5226 | 21.9299 | [0.4234225168709991, 0.6471052414832671] |
| singleton_ranking_same_k | 3 | 0.1079 | 0.8458 | 25.6515 | [0.6752129098977802, 1.0490580384123975] |
| greedy_same_k | 3 | 0.0861 | 0.0733 | 12.8999 | [0.08100629893841427, 0.09549430017260799] |
| unrestricted_same_k | 3 | 0.0861 | 0.0733 | 12.8999 | [0.08100629893841427, 0.09549430017260799] |
| random_same_k_0 | 3 | 0.9619 | 0.9152 | 1.8438 | [0.9307400213663163, 0.9924200396611915] |
| random_same_k_1 | 3 | 0.0967 | 0.5758 | 21.0764 | [0.4779729517959763, 0.6933675752687887] |
| random_same_k_2 | 3 | 1.7848 | 0.8938 | 12.5324 | [1.5960108192601996, 2.015402048292874] |
| random_same_k_3 | 3 | 0.1903 | 0.3270 | 12.7862 | [0.28088939728458817, 0.37269056410473295] |
| random_same_k_4 | 3 | 0.0967 | 0.5758 | 21.0764 | [0.4779729517959763, 0.6933675752687887] |
| validation_best_random_same_k | 3 | 0.1903 | 0.3270 | 12.7862 | [0.28088939728458817, 0.37269056410473295] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.24542868084036873, [0.1983933135951267, 0.28523147306933483]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.12618936707859882, [0.11945530782104974, 0.13314060320230467]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
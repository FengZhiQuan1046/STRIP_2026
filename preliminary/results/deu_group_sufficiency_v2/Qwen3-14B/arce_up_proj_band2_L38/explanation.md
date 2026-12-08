# Conditional group sufficiency and necessity

Motif: `arce_up_proj_band2_L38`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(37, 'down_proj', 1), (37, 'up_proj', 2), (37, 'up_proj', 3)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1554 | 0.1458 | 0.3734 | [0.1351754633256356, 0.1775890609160716] |
| original_graph | 4 | 0.0514 | 0.0557 | 0.2895 | [0.04042020572535978, 0.07004656220759473] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.2896 | [0.0, 0.0] |
| best_single | 1 | 0.4306 | 0.3746 | 0.1830 | [0.4004679568484525, 0.4564589968592587] |
| singleton_ranking_same_k | 3 | 0.2690 | 0.2732 | 0.3177 | [0.22075384257920594, 0.3284612777918782] |
| greedy_same_k | 3 | 0.1554 | 0.1458 | 0.3734 | [0.1351754633256356, 0.1775890609160716] |
| unrestricted_same_k | 3 | 0.1554 | 0.1458 | 0.3734 | [0.1351754633256356, 0.1775890609160716] |
| random_same_k_0 | 3 | 0.4251 | 0.3585 | 0.1821 | [0.3943576004993636, 0.4526706228994403] |
| random_same_k_1 | 3 | 0.2690 | 0.2732 | 0.3177 | [0.22075384257920594, 0.3284612777918782] |
| random_same_k_2 | 3 | 0.6780 | 0.6170 | 0.1630 | [0.6529104496964476, 0.7030942107131741] |
| random_same_k_3 | 3 | 0.7676 | 0.6516 | 0.3024 | [0.7286288862095849, 0.8064475891872308] |
| random_same_k_4 | 3 | 0.2690 | 0.2732 | 0.3177 | [0.22075384257920594, 0.3284612777918782] |
| validation_best_random_same_k | 3 | 0.2690 | 0.2732 | 0.3177 | [0.22075384257920594, 0.3284612777918782] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.36049536809517574, [0.2891240740097299, 0.41859699851969234]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.36049536809517574, [0.2891240740097299, 0.41859699851969234]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
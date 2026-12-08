# Conditional group sufficiency and necessity

Motif: `boolq_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 1), (6, 'down_proj', 4), (6, 'down_proj', 0), (6, 'down_proj', 6)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.5757 | 0.6364 | 3.7724 | [0.586722919273607, 0.6958566266043738] |
| original_graph | 4 | 0.5757 | 0.6364 | 3.7724 | [0.586722919273607, 0.6958566266043738] |
| all_pool | 6 | 0.0000 | 0.0000 | 4.5315 | [0.0, 0.0] |
| best_single | 1 | 0.4788 | 0.7856 | 5.2777 | [0.7224768646853438, 0.863638391784041] |
| singleton_ranking_same_k | 4 | 0.4234 | 0.7172 | 4.4012 | [0.6483394672631805, 0.7871553747429547] |
| greedy_same_k | 4 | 0.5814 | 0.6771 | 5.7003 | [0.5972485558429306, 0.7726853178841747] |
| unrestricted_same_k | 4 | 0.2356 | 0.4063 | 4.6055 | [0.3359656693155985, 0.47888836723455164] |
| random_same_k_0 | 4 | 0.5814 | 0.6771 | 5.7003 | [0.5972485558429306, 0.7726853178841747] |
| random_same_k_1 | 4 | 0.2356 | 0.4063 | 4.6055 | [0.3359656693155985, 0.47888836723455164] |
| random_same_k_2 | 4 | 0.7038 | 0.5175 | 4.1165 | [0.6347193096249424, 0.8033249779529051] |
| random_same_k_3 | 4 | 0.7038 | 0.5175 | 4.1165 | [0.6347193096249424, 0.8033249779529051] |
| random_same_k_4 | 4 | 0.2356 | 0.4063 | 4.6055 | [0.3359656693155985, 0.47888836723455164] |
| validation_best_random_same_k | 4 | 0.2356 | 0.4063 | 4.6055 | [0.3359656693155985, 0.47888836723455164] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.6869955484336527, [0.6319183815269818, 0.74856599767376]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.29848507277212427, [0.24679373920586975, 0.34634134390999194]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
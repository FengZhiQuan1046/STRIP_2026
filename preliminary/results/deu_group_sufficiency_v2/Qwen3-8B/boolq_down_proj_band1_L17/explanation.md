# Conditional group sufficiency and necessity

Motif: `boolq_down_proj_band1_L17`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(16, 'up_proj', 10), (16, 'down_proj', 6), (16, 'down_proj', 43), (16, 'down_proj', 13)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.4894 | 0.4933 | 1.0117 | [0.4419984078093048, 0.5411456759806363] |
| original_graph | 4 | 0.4894 | 0.4933 | 1.0117 | [0.4419984078093048, 0.5411456759806363] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.9060 | [0.0, 0.0] |
| best_single | 1 | 0.6841 | 0.7003 | 0.3675 | [0.6785407155244003, 0.7237909667684032] |
| singleton_ranking_same_k | 4 | 0.1051 | 0.1126 | 0.6444 | [0.07687456050928654, 0.14754623432880165] |
| greedy_same_k | 4 | 0.1961 | 0.1860 | 0.5619 | [0.17371788751234296, 0.22099804947538407] |
| unrestricted_same_k | 4 | 0.1961 | 0.1860 | 0.5619 | [0.17371788751234296, 0.22099804947538407] |
| random_same_k_0 | 4 | 0.3037 | 0.2825 | 0.7370 | [0.2808385245490745, 0.32699532708646506] |
| random_same_k_1 | 4 | 0.3982 | 0.3478 | 0.7973 | [0.35156515644541303, 0.4407734479416194] |
| random_same_k_2 | 4 | 0.5223 | 0.4952 | 0.9309 | [0.48650180466572707, 0.5529549723081606] |
| random_same_k_3 | 4 | 0.5223 | 0.4952 | 0.9309 | [0.48650180466572707, 0.5529549723081606] |
| random_same_k_4 | 4 | 0.3982 | 0.3478 | 0.7973 | [0.35156515644541303, 0.4407734479416194] |
| validation_best_random_same_k | 4 | 0.3037 | 0.2825 | 0.7370 | [0.2808385245490745, 0.32699532708646506] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.3928355254832654, [0.347228761714291, 0.43220635469788127]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.3895022200319027, [0.3438757629312512, 0.42914614596305206]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
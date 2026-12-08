# Conditional group sufficiency and necessity

Motif: `siqa_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 3), (6, 'down_proj', 29), (6, 'down_proj', 33), (6, 'down_proj', 0)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.9650 | 0.3806 | 3.1841 | [0.8849247960026646, 1.057464398915345] |
| original_graph | 4 | 0.9650 | 0.3806 | 3.1841 | [0.8849247960026646, 1.057464398915345] |
| all_pool | 6 | 0.0000 | 0.0000 | 3.0299 | [0.0, 0.0] |
| best_single | 1 | 0.3954 | 0.3389 | 1.4275 | [0.3458564193354206, 0.45302895300130813] |
| singleton_ranking_same_k | 4 | 0.7428 | 1.5187 | 2.8650 | [1.3712532850126469, 1.6643231801503953] |
| greedy_same_k | 4 | 0.6750 | 0.7076 | 3.8979 | [0.6530632681231977, 0.7809595154058826] |
| unrestricted_same_k | 4 | 0.6750 | 0.7076 | 3.8979 | [0.6530632681231977, 0.7809595154058826] |
| random_same_k_0 | 4 | 0.6750 | 0.7076 | 3.8979 | [0.6530632681231977, 0.7809595154058826] |
| random_same_k_1 | 4 | 1.3117 | 0.5683 | 2.3654 | [1.2369975873920618, 1.4126934336647567] |
| random_same_k_2 | 4 | 0.9936 | 1.2567 | 3.4831 | [1.1465116426479687, 1.3660156636296552] |
| random_same_k_3 | 4 | 0.9936 | 1.2567 | 3.4831 | [1.1465116426479687, 1.3660156636296552] |
| random_same_k_4 | 4 | 1.3117 | 0.5683 | 2.3654 | [1.2369975873920618, 1.4126934336647567] |
| validation_best_random_same_k | 4 | 0.6750 | 0.7076 | 3.8979 | [0.6530632681231977, 0.7809595154058826] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.3954284078035605, [0.3458564193354206, 0.45302895300130813]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.3954284078035605, [0.33587984235860696, 0.45302895300130813]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
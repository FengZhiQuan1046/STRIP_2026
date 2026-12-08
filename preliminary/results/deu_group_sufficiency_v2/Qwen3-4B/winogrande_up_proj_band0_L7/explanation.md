# Conditional group sufficiency and necessity

Motif: `winogrande_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 33), (6, 'down_proj', 5), (6, 'down_proj', 16)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1532 | 0.0905 | 3.7160 | [0.14385375467629896, 0.16296739958802206] |
| original_graph | 4 | 0.1397 | 0.0732 | 3.5487 | [0.12600452748479615, 0.15373992863566582] |
| all_pool | 6 | 0.0000 | 0.0000 | 3.6667 | [0.0, 0.0] |
| best_single | 1 | 0.5337 | 0.2418 | 1.5907 | [0.5144546293762259, 0.5557674453583631] |
| singleton_ranking_same_k | 3 | 0.5911 | 0.5320 | 2.4359 | [0.5645114813432184, 0.619605341032504] |
| greedy_same_k | 3 | 0.1532 | 0.0905 | 3.7160 | [0.14385375467629896, 0.16296739958802206] |
| unrestricted_same_k | 3 | 0.1532 | 0.0905 | 3.7160 | [0.14385375467629896, 0.16296739958802206] |
| random_same_k_0 | 3 | 1.0444 | 0.9255 | 1.1811 | [1.0225062219741747, 1.065770882255715] |
| random_same_k_1 | 3 | 0.8176 | 0.7356 | 2.5035 | [0.7903491446642271, 0.8411037700754935] |
| random_same_k_2 | 3 | 0.5239 | 0.2029 | 1.5038 | [0.503566015733805, 0.5461826195594861] |
| random_same_k_3 | 3 | 0.5849 | 0.4044 | 2.4231 | [0.560318531161904, 0.6128973249253811] |
| random_same_k_4 | 3 | 0.8176 | 0.7356 | 2.5035 | [0.7903491446642271, 0.8411037700754935] |
| validation_best_random_same_k | 3 | 0.5239 | 0.2029 | 1.5038 | [0.503566015733805, 0.5461826195594861] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.4229673833332221, [0.4037079297500043, 0.4538930706243363]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.4229673833332221, [0.4034676231826448, 0.4433172327281997]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
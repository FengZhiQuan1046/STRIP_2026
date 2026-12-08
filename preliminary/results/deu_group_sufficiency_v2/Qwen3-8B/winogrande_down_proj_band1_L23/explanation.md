# Conditional group sufficiency and necessity

Motif: `winogrande_down_proj_band1_L23`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(22, 'up_proj', 0), (22, 'up_proj', 6), (22, 'down_proj', 13), (22, 'down_proj', 14)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3100 | 0.2916 | 0.4153 | [0.26122588991846296, 0.3694522146787264] |
| original_graph | 4 | 0.3100 | 0.2916 | 0.4153 | [0.26122588991846296, 0.3694522146787264] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.3577 | [0.0, 0.0] |
| best_single | 1 | 0.6485 | 0.7998 | 0.2679 | [0.6856734233875067, 0.9334127878575491] |
| singleton_ranking_same_k | 4 | 0.9469 | 0.9240 | 0.3005 | [0.8177133936052867, 1.1063006443594898] |
| greedy_same_k | 4 | 0.2924 | 0.1978 | 0.3506 | [0.23377289930293532, 0.33605466663560235] |
| unrestricted_same_k | 4 | 0.2924 | 0.1978 | 0.3506 | [0.23377289930293532, 0.33605466663560235] |
| random_same_k_0 | 4 | 1.4949 | 1.4691 | 0.1918 | [1.3724688735987562, 1.6383839615249796] |
| random_same_k_1 | 4 | 0.4779 | 0.5203 | 0.3896 | [0.4697604624065731, 0.5764586161428057] |
| random_same_k_2 | 4 | 1.1701 | 0.9462 | 0.2268 | [1.0605472045735505, 1.2857761888607688] |
| random_same_k_3 | 4 | 1.1701 | 0.9462 | 0.2268 | [1.0605472045735505, 1.2857761888607688] |
| random_same_k_4 | 4 | 0.4779 | 0.5203 | 0.3896 | [0.4697604624065731, 0.5764586161428057] |
| validation_best_random_same_k | 4 | 0.4779 | 0.5203 | 0.3896 | [0.4697604624065731, 0.5764586161428057] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.2728844851213143, [0.20323805758113414, 0.3225772037157079]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.2728844851213143, [0.20323805758113414, 0.3225772037157079]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
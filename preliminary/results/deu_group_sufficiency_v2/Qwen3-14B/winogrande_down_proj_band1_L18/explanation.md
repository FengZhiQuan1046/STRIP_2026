# Conditional group sufficiency and necessity

Motif: `winogrande_down_proj_band1_L18`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(17, 'down_proj', 0), (17, 'up_proj', 97), (17, 'down_proj', 26), (17, 'up_proj', 23)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.4360 | 0.4124 | 0.8975 | [0.38743381446682884, 0.48788167561322454] |
| original_graph | 4 | 0.4360 | 0.4124 | 0.8975 | [0.38743381446682884, 0.48788167561322454] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.7525 | [0.0, 0.0] |
| best_single | 1 | 0.8598 | 0.8996 | 0.1752 | [0.865670395876422, 0.9265972861901333] |
| singleton_ranking_same_k | 4 | 0.9940 | 0.9931 | 0.2676 | [0.9156116821077934, 1.0962176420870184] |
| greedy_same_k | 4 | 0.4360 | 0.4124 | 0.8975 | [0.38743381446682884, 0.48788167561322454] |
| unrestricted_same_k | 4 | 0.2446 | 0.2192 | 0.7365 | [0.20520635611152932, 0.28629436906785366] |
| random_same_k_0 | 4 | 0.9940 | 0.9931 | 0.2676 | [0.9156116821077934, 1.0962176420870184] |
| random_same_k_1 | 4 | 0.2446 | 0.2192 | 0.7365 | [0.20520635611152932, 0.28629436906785366] |
| random_same_k_2 | 4 | 1.4388 | 1.4811 | 0.3826 | [1.3894791999780312, 1.5903606083479094] |
| random_same_k_3 | 4 | 1.4388 | 1.4811 | 0.3826 | [1.3894791999780312, 1.5903606083479094] |
| random_same_k_4 | 4 | 0.2446 | 0.2192 | 0.7365 | [0.20520635611152932, 0.28629436906785366] |
| validation_best_random_same_k | 4 | 0.2446 | 0.2192 | 0.7365 | [0.20520635611152932, 0.28629436906785366] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.6558024536741375, [0.5868405962531045, 0.7356468861866375]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.6558024536741375, [0.5868405962531045, 0.7356468861866375]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
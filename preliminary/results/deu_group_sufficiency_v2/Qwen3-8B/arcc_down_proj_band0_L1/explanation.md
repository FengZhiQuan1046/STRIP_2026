# Conditional group sufficiency and necessity

Motif: `arcc_down_proj_band0_L1`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(0, 'down_proj', 0), (0, 'up_proj', 134), (0, 'up_proj', 240), (0, 'up_proj', 16)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0262 | 0.2501 | 8.6028 | [0.2070733152429149, 0.3090708498752487] |
| original_graph | 4 | 0.0262 | 0.2501 | 8.6028 | [0.2070733152429149, 0.3090708498752487] |
| all_pool | 6 | 0.0000 | 0.0000 | 7.2163 | [0.0, 0.0] |
| best_single | 1 | 0.0327 | 0.2581 | 8.5081 | [0.2098773967833865, 0.3256371506200568] |
| singleton_ranking_same_k | 4 | 0.0291 | 0.2706 | 8.7465 | [0.2266308947376812, 0.3314771870380341] |
| greedy_same_k | 4 | 0.0069 | 0.0382 | 7.1765 | [0.030387690830488583, 0.046271389994984084] |
| unrestricted_same_k | 4 | 0.0069 | 0.0382 | 7.1765 | [0.030387690830488583, 0.046271389994984084] |
| random_same_k_0 | 4 | 1.2062 | 1.0159 | 1.9614 | [1.1567032507499748, 1.2792113538562964] |
| random_same_k_1 | 4 | 0.0044 | 0.0390 | 7.1750 | [0.03273790630601094, 0.0450169231896984] |
| random_same_k_2 | 4 | 1.2215 | 1.0176 | 2.0207 | [1.171493597724211, 1.2938019553071327] |
| random_same_k_3 | 4 | 1.2215 | 1.0176 | 2.0207 | [1.171493597724211, 1.2938019553071327] |
| random_same_k_4 | 4 | 0.0044 | 0.0390 | 7.1750 | [0.03273790630601094, 0.0450169231896984] |
| validation_best_random_same_k | 4 | 0.0044 | 0.0390 | 7.1750 | [0.03273790630601094, 0.0450169231896984] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.23251394842758505, [0.18557083452962972, 0.29799835649190265]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.026969359851517924, [0.022261982020118046, 0.03339861190176962]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
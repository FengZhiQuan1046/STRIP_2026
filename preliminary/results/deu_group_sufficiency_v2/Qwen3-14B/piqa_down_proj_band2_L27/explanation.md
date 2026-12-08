# Conditional group sufficiency and necessity

Motif: `piqa_down_proj_band2_L27`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(26, 'down_proj', 0), (26, 'down_proj', 1), (26, 'up_proj', 0), (26, 'down_proj', 2)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1361 | 0.1337 | 0.6297 | [0.0968090040439918, 0.1761018469761758] |
| original_graph | 4 | 0.1361 | 0.1337 | 0.6297 | [0.0968090040439918, 0.1761018469761758] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6610 | [0.0, 0.0] |
| best_single | 1 | 0.7611 | 0.7286 | 0.1891 | [0.686970357049928, 0.8488044216116831] |
| singleton_ranking_same_k | 4 | 0.7518 | 0.8294 | 0.5022 | [0.717240596085613, 0.9330077133447632] |
| greedy_same_k | 4 | 0.7518 | 0.8294 | 0.5022 | [0.717240596085613, 0.9330077133447632] |
| unrestricted_same_k | 4 | 0.1361 | 0.1337 | 0.6297 | [0.0968090040439918, 0.1761018469761758] |
| random_same_k_0 | 4 | 1.3684 | 1.2968 | 0.4962 | [1.2271036549816876, 1.5288639081938435] |
| random_same_k_1 | 4 | 0.4623 | 0.4217 | 0.6864 | [0.37158199020251736, 0.5301231854904833] |
| random_same_k_2 | 4 | 1.3104 | 1.4262 | 0.6992 | [1.2762866654091363, 1.5691076980637488] |
| random_same_k_3 | 4 | 1.3104 | 1.4262 | 0.6992 | [1.2762866654091363, 1.5691076980637488] |
| random_same_k_4 | 4 | 0.4623 | 0.4217 | 0.6864 | [0.37158199020251736, 0.5301231854904833] |
| validation_best_random_same_k | 4 | 0.4623 | 0.4217 | 0.6864 | [0.37158199020251736, 0.5301231854904833] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.42856310916467505, [0.3369537231639158, 0.49114849914967884]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.42856310916467505, [0.3369537231639158, 0.4886832563203178]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `winogrande_up_proj_band2_L37`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(36, 'up_proj', 0), (36, 'up_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.0980 | 0.1725 | 2.3627 | [0.1602649272247212, 0.18456269626886002] |
| original_graph | 4 | 0.0423 | 0.0264 | 2.3424 | [0.03346810402330017, 0.051712138480947176] |
| all_pool | 6 | 0.0000 | 0.0000 | 2.2909 | [0.0, 0.0] |
| best_single | 1 | 0.1857 | 0.2620 | 1.9701 | [0.24834533571213244, 0.2745808572772612] |
| singleton_ranking_same_k | 2 | 0.0817 | 0.0542 | 2.3533 | [0.0660576904398765, 0.09822036719824254] |
| greedy_same_k | 2 | 0.0980 | 0.1725 | 2.3627 | [0.1602649272247212, 0.18456269626886002] |
| unrestricted_same_k | 2 | 0.0980 | 0.1725 | 2.3627 | [0.1602649272247212, 0.18456269626886002] |
| random_same_k_0 | 2 | 1.0202 | 1.1118 | 0.4227 | [1.0978490250407964, 1.1247475603741144] |
| random_same_k_1 | 2 | 0.0817 | 0.0542 | 2.3533 | [0.0660576904398765, 0.09822036719824254] |
| random_same_k_2 | 2 | 0.9615 | 1.0325 | 0.2298 | [1.0134421454757263, 1.0504580117899616] |
| random_same_k_3 | 2 | 0.9615 | 1.0325 | 0.2298 | [1.0134421454757263, 1.0504580117899616] |
| random_same_k_4 | 2 | 0.0817 | 0.0542 | 2.3533 | [0.0660576904398765, 0.09822036719824254] |
| validation_best_random_same_k | 2 | 0.0817 | 0.0542 | 2.3533 | [0.0660576904398765, 0.09822036719824254] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.2620175761023304, [0.24834533571213244, 0.2745808572772612]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.1856930969341093, [0.17198109355487085, 0.1984642670497907]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
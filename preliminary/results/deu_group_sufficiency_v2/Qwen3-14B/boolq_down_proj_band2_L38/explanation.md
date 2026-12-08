# Conditional group sufficiency and necessity

Motif: `boolq_down_proj_band2_L38`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(37, 'up_proj', 3), (37, 'down_proj', 0), (37, 'down_proj', 1), (37, 'down_proj', 5119)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1369 | 0.1498 | 0.4707 | [0.11440948713008835, 0.19832763717969557] |
| original_graph | 4 | 0.1369 | 0.1498 | 0.4707 | [0.11440948713008835, 0.19832763717969557] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.4702 | [0.0, 0.0] |
| best_single | 1 | 0.8686 | 0.9115 | 0.1363 | [0.7458358159058573, 1.0279530003935262] |
| singleton_ranking_same_k | 4 | 0.6039 | 0.6956 | 0.2767 | [0.556058635993281, 0.8860962524322451] |
| greedy_same_k | 4 | 0.6039 | 0.6956 | 0.2767 | [0.556058635993281, 0.8860962524322451] |
| unrestricted_same_k | 4 | 0.1369 | 0.1498 | 0.4707 | [0.11440948713008835, 0.19832763717969557] |
| random_same_k_0 | 4 | 0.6039 | 0.6956 | 0.2767 | [0.556058635993281, 0.8860962524322451] |
| random_same_k_1 | 4 | 0.5662 | 0.5792 | 0.3430 | [0.401242245616454, 0.7212211531203492] |
| random_same_k_2 | 4 | 1.3364 | 1.2869 | 0.4055 | [1.0053588551847608, 1.7562578049063142] |
| random_same_k_3 | 4 | 1.3364 | 1.2869 | 0.4055 | [1.0053588551847608, 1.7562578049063142] |
| random_same_k_4 | 4 | 0.5662 | 0.5792 | 0.3430 | [0.401242245616454, 0.7212211531203492] |
| validation_best_random_same_k | 4 | 0.5662 | 0.5792 | 0.3430 | [0.401242245616454, 0.7212211531203492] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.5842289166231269, [0.4066479565608975, 0.7030467106239771]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.5668281500093667, [0.3760286977055237, 0.6658064805839526]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
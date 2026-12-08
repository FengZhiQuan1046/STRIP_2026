# Conditional group sufficiency and necessity

Motif: `winogrande_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 1), (6, 'down_proj', 4), (6, 'up_proj', 13), (6, 'up_proj', 0)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.5385 | 0.0893 | 4.2282 | [0.514460091971577, 0.5634317590671755] |
| original_graph | 4 | 0.5385 | 0.0893 | 4.2282 | [0.514460091971577, 0.5634317590671755] |
| all_pool | 6 | 0.0000 | 0.0000 | 3.8672 | [0.0, 0.0] |
| best_single | 1 | 0.7035 | 0.4010 | 4.7080 | [0.6796729957636818, 0.7264435828920535] |
| singleton_ranking_same_k | 4 | 0.5403 | 0.3449 | 3.6721 | [0.5227834145469888, 0.5610237218380763] |
| greedy_same_k | 4 | 0.2089 | 0.2300 | 3.3682 | [0.2135076277912454, 0.24790958354681641] |
| unrestricted_same_k | 4 | 0.2089 | 0.2300 | 3.3682 | [0.2135076277912454, 0.24790958354681641] |
| random_same_k_0 | 4 | 0.6707 | 0.4439 | 2.4146 | [0.647516581239042, 0.6935270879018712] |
| random_same_k_1 | 4 | 0.1558 | 0.3086 | 3.7296 | [0.29456938191079257, 0.323340498744108] |
| random_same_k_2 | 4 | 0.7607 | 0.3882 | 2.4878 | [0.730176391490038, 0.7866212947500066] |
| random_same_k_3 | 4 | 0.7607 | 0.3882 | 2.4878 | [0.730176391490038, 0.7866212947500066] |
| random_same_k_4 | 4 | 0.1558 | 0.3086 | 3.7296 | [0.29456938191079257, 0.323340498744108] |
| validation_best_random_same_k | 4 | 0.1558 | 0.3086 | 3.7296 | [0.29456938191079257, 0.323340498744108] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.5344484047541772, [0.5161506317878563, 0.5554561126716241]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.5344484047541772, [0.5161506317878563, 0.5554561126716241]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
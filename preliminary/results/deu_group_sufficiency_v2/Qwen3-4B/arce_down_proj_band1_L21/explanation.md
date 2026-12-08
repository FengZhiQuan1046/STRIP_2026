# Conditional group sufficiency and necessity

Motif: `arce_down_proj_band1_L21`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(20, 'down_proj', 4), (20, 'up_proj', 6), (20, 'down_proj', 5), (20, 'up_proj', 22)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3836 | 0.3046 | 1.2770 | [0.35390981248256287, 0.41311319538874847] |
| original_graph | 4 | 0.3836 | 0.3046 | 1.2770 | [0.35390981248256287, 0.41311319538874847] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.8862 | [0.0, 0.0] |
| best_single | 1 | 0.6127 | 0.5219 | 0.5827 | [0.5857839625244119, 0.6383432599480193] |
| singleton_ranking_same_k | 4 | 0.3696 | 0.3799 | 0.9301 | [0.33350490706907615, 0.42911853228588] |
| greedy_same_k | 4 | 0.2334 | 0.2170 | 0.5288 | [0.20693126213288288, 0.2595342770661233] |
| unrestricted_same_k | 4 | 0.2334 | 0.2170 | 0.5288 | [0.20693126213288288, 0.2595342770661233] |
| random_same_k_0 | 4 | 0.8939 | 0.6965 | 0.4161 | [0.8518694416274947, 0.9432174876200409] |
| random_same_k_1 | 4 | 0.3696 | 0.3799 | 0.9301 | [0.33350490706907615, 0.42911853228588] |
| random_same_k_2 | 4 | 0.6566 | 0.4807 | 0.6220 | [0.6222640165395628, 0.6981887515420617] |
| random_same_k_3 | 4 | 0.6566 | 0.4807 | 0.6220 | [0.6222640165395628, 0.6981887515420617] |
| random_same_k_4 | 4 | 0.3696 | 0.3799 | 0.9301 | [0.33350490706907615, 0.42911853228588] |
| validation_best_random_same_k | 4 | 0.3696 | 0.3799 | 0.9301 | [0.33350490706907615, 0.42911853228588] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.4575915177790713, [0.42186675176031285, 0.48500765367779297]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.4575915177790713, [0.42186675176031285, 0.48500765367779297]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `arcc_up_proj_band0_L3`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(2, 'down_proj', 2), (2, 'up_proj', 4), (2, 'up_proj', 5), (2, 'down_proj', 0)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.6177 | 1.0293 | 3.0857 | [0.8326118012856181, 1.4152679096395417] |
| original_graph | 4 | 0.6177 | 1.0293 | 3.0857 | [0.8326118012856181, 1.4152679096395417] |
| all_pool | 6 | 0.0000 | 0.0000 | 2.7954 | [0.0, 0.0] |
| best_single | 1 | 1.0454 | 1.0163 | 0.4330 | [0.964653944305274, 1.3467825325359684] |
| singleton_ranking_same_k | 4 | 0.8029 | 1.0612 | 1.0578 | [0.9288948032136788, 1.2027248517376463] |
| greedy_same_k | 4 | 0.8029 | 1.0612 | 1.0578 | [0.9288948032136788, 1.2027248517376463] |
| unrestricted_same_k | 4 | 0.4763 | 0.4859 | 2.9995 | [0.3808424723828698, 0.6746424970237115] |
| random_same_k_0 | 4 | 1.9474 | 1.1160 | 0.9117 | [1.5047084226054923, 2.7347179753681554] |
| random_same_k_1 | 4 | 1.6024 | 1.7176 | 3.0301 | [1.4923056673716244, 2.316247881485447] |
| random_same_k_2 | 4 | 0.4763 | 0.4859 | 2.9995 | [0.3808424723828698, 0.6746424970237115] |
| random_same_k_3 | 4 | 0.4763 | 0.4859 | 2.9995 | [0.3808424723828698, 0.6746424970237115] |
| random_same_k_4 | 4 | 1.6024 | 1.7176 | 3.0301 | [1.4923056673716244, 2.316247881485447] |
| validation_best_random_same_k | 4 | 0.4763 | 0.4859 | 2.9995 | [0.3808424723828698, 0.6746424970237115] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.6737031599123185, [0.5142717924077322, 0.8885411460171958]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.26977978638179756, [0.1976486099679438, 0.3929402367968306]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
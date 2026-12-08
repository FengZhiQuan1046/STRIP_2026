# Conditional group sufficiency and necessity

Motif: `arce_up_proj_band0_L1`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(0, 'down_proj', 0), (0, 'up_proj', 0), (0, 'down_proj', 1), (0, 'down_proj', 4)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0462 | 0.4846 | 5.6323 | [0.43091029593873353, 0.5369021043622392] |
| original_graph | 4 | 0.0462 | 0.4846 | 5.6323 | [0.43091029593873353, 0.5369021043622392] |
| all_pool | 6 | 0.0000 | 0.0000 | 5.8335 | [0.0, 0.0] |
| best_single | 1 | 0.0908 | 0.4649 | 5.2643 | [0.4066934961742305, 0.5224720876010379] |
| singleton_ranking_same_k | 4 | 0.0424 | 0.1441 | 6.6095 | [0.10909556759734959, 0.17830758168466426] |
| greedy_same_k | 4 | 0.0495 | 0.0914 | 6.0513 | [0.07070630906721949, 0.11584692270891499] |
| unrestricted_same_k | 4 | 0.0495 | 0.0914 | 6.0513 | [0.07070630906721949, 0.11584692270891499] |
| random_same_k_0 | 4 | 0.7077 | 0.9983 | 2.0921 | [0.9894581369047132, 1.007085213949448] |
| random_same_k_1 | 4 | 0.0679 | 0.2544 | 6.7037 | [0.1969969969013868, 0.31239713395272767] |
| random_same_k_2 | 4 | 0.6864 | 0.9927 | 2.7851 | [0.9832303418803229, 1.001837113675927] |
| random_same_k_3 | 4 | 0.6864 | 0.9927 | 2.7851 | [0.9832303418803229, 1.001837113675927] |
| random_same_k_4 | 4 | 0.0679 | 0.2544 | 6.7037 | [0.1969969969013868, 0.31239713395272767] |
| validation_best_random_same_k | 4 | 0.0679 | 0.2544 | 6.7037 | [0.1969969969013868, 0.31239713395272767] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.4280022505332089, [0.36943562287657133, 0.48743719818499126]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.06454810931648043, [0.05375059640829121, 0.07603736084595435]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
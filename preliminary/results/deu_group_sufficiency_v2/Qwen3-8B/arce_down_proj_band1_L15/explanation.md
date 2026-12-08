# Conditional group sufficiency and necessity

Motif: `arce_down_proj_band1_L15`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(14, 'down_proj', 0), (14, 'up_proj', 18), (14, 'up_proj', 6)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1690 | 0.1086 | 0.4068 | [0.14696733235793707, 0.19154168845071792] |
| original_graph | 4 | 0.0264 | 0.0333 | 0.6008 | [0.0257119272237928, 0.041210354318919694] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6359 | [0.0, 0.0] |
| best_single | 1 | 0.5379 | 0.3167 | 0.3219 | [0.5024817471455832, 0.5715131060585725] |
| singleton_ranking_same_k | 3 | 0.1690 | 0.1086 | 0.4068 | [0.14696733235793707, 0.19154168845071792] |
| greedy_same_k | 3 | 0.1690 | 0.1086 | 0.4068 | [0.14696733235793707, 0.19154168845071792] |
| unrestricted_same_k | 3 | 0.1690 | 0.1086 | 0.4068 | [0.14696733235793707, 0.19154168845071792] |
| random_same_k_0 | 3 | 0.9417 | 0.8247 | 0.1529 | [0.9200246306359884, 0.9631967353501536] |
| random_same_k_1 | 3 | 0.1690 | 0.1086 | 0.4068 | [0.14696733235793707, 0.19154168845071792] |
| random_same_k_2 | 3 | 0.8688 | 0.6653 | 0.3069 | [0.8365771921015804, 0.9001916373080767] |
| random_same_k_3 | 3 | 0.3968 | 0.2388 | 0.5745 | [0.36916971127215187, 0.4232889692556499] |
| random_same_k_4 | 3 | 0.1690 | 0.1086 | 0.4068 | [0.14696733235793707, 0.19154168845071792] |
| validation_best_random_same_k | 3 | 0.1690 | 0.1086 | 0.4068 | [0.14696733235793707, 0.19154168845071792] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.3404498990967908, [0.31114590241433887, 0.3673890965217545]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.3404498990967908, [0.31114590241433887, 0.3673890965217545]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
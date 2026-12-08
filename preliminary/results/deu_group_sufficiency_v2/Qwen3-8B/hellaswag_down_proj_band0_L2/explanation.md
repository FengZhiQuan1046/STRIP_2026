# Conditional group sufficiency and necessity

Motif: `hellaswag_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0), (1, 'up_proj', 0), (1, 'down_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1513 | 0.1661 | 3.3571 | [0.14049097878339473, 0.19353467590163276] |
| original_graph | 4 | 0.0751 | 0.1814 | 3.8635 | [0.16568235800492526, 0.2013718650165864] |
| all_pool | 6 | 0.0000 | 0.0000 | 3.9811 | [0.0, 0.0] |
| best_single | 1 | 0.1353 | 0.5590 | 6.7396 | [0.4477881204172367, 0.676563474885328] |
| singleton_ranking_same_k | 3 | 0.3112 | 0.5421 | 5.1065 | [0.47540516955762635, 0.6154872225637947] |
| greedy_same_k | 3 | 0.1513 | 0.1661 | 3.3571 | [0.14049097878339473, 0.19353467590163276] |
| unrestricted_same_k | 3 | 0.1513 | 0.1661 | 3.3571 | [0.14049097878339473, 0.19353467590163276] |
| random_same_k_0 | 3 | 0.4978 | 0.4872 | 2.8673 | [0.4748126298775419, 0.5294745954865743] |
| random_same_k_1 | 3 | 0.2391 | 0.6620 | 7.0356 | [0.5561708433705044, 0.7800081625660494] |
| random_same_k_2 | 3 | 1.5434 | 0.7712 | 5.9477 | [1.3701994234701342, 1.7473650094919102] |
| random_same_k_3 | 3 | 0.4980 | 0.3720 | 3.0452 | [0.48331103045206547, 0.5143316555728304] |
| random_same_k_4 | 3 | 0.2391 | 0.6620 | 7.0356 | [0.5561708433705044, 0.7800081625660494] |
| validation_best_random_same_k | 3 | 0.4980 | 0.3720 | 3.0452 | [0.48331103045206547, 0.5143316555728304] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.5103433766075576, [0.41617545172969667, 0.6044329525269493]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.13528213038946163, [0.10152560163302134, 0.16031488718674758]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
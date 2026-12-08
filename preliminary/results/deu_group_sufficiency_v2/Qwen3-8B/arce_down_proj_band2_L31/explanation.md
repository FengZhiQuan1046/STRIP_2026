# Conditional group sufficiency and necessity

Motif: `arce_down_proj_band2_L31`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(30, 'up_proj', 0), (30, 'down_proj', 0), (30, 'down_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1952 | 0.1714 | 0.3390 | [0.17808556209157542, 0.21370404510930802] |
| original_graph | 4 | 0.0777 | 0.0912 | 0.3104 | [0.07383519226390105, 0.11105714181520455] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.3362 | [0.0, 0.0] |
| best_single | 1 | 0.5627 | 0.3764 | 0.4436 | [0.5303522262389274, 0.5975342254692598] |
| singleton_ranking_same_k | 3 | 0.5483 | 0.3809 | 0.4772 | [0.4832368132182408, 0.6165412862995343] |
| greedy_same_k | 3 | 0.4253 | 0.2090 | 0.4811 | [0.39474408517931964, 0.4568826577266028] |
| unrestricted_same_k | 3 | 0.1952 | 0.1714 | 0.3390 | [0.17808556209157542, 0.21370404510930802] |
| random_same_k_0 | 3 | 0.7246 | 0.4777 | 0.1129 | [0.6732621914958599, 0.7714138753516175] |
| random_same_k_1 | 3 | 0.4685 | 0.1856 | 0.4619 | [0.38058246866353973, 0.5553396145658444] |
| random_same_k_2 | 3 | 0.8517 | 0.8368 | 0.2649 | [0.8249893815237437, 0.8840856392323712] |
| random_same_k_3 | 3 | 0.5709 | 0.3573 | 0.4108 | [0.5042452087376577, 0.6364365548220609] |
| random_same_k_4 | 3 | 0.4685 | 0.1856 | 0.4619 | [0.38058246866353973, 0.5553396145658444] |
| validation_best_random_same_k | 3 | 0.4685 | 0.1856 | 0.4619 | [0.38058246866353973, 0.5553396145658444] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.480283470346233, [0.4193347497336604, 0.5474952113963406]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.480283470346233, [0.4193347497336604, 0.5474952113963406]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
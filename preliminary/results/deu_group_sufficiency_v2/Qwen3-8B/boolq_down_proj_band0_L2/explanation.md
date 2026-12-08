# Conditional group sufficiency and necessity

Motif: `boolq_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0), (1, 'up_proj', 0), (1, 'up_proj', 1), (1, 'down_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0456 | 0.1635 | 7.6599 | [0.1537711127237961, 0.17373975355404625] |
| original_graph | 4 | 0.0456 | 0.1635 | 7.6599 | [0.1537711127237961, 0.17373975355404625] |
| all_pool | 6 | 0.0000 | 0.0000 | 8.2149 | [0.0, 0.0] |
| best_single | 1 | 0.0913 | 0.9739 | 6.6687 | [0.8496854911257282, 1.107774359407549] |
| singleton_ranking_same_k | 4 | 0.2022 | 1.1284 | 10.4247 | [1.0159876084636055, 1.2510146784286358] |
| greedy_same_k | 4 | 0.0456 | 0.1635 | 7.6599 | [0.1537711127237961, 0.17373975355404625] |
| unrestricted_same_k | 4 | 0.0456 | 0.1635 | 7.6599 | [0.1537711127237961, 0.17373975355404625] |
| random_same_k_0 | 4 | 3.0425 | 0.8247 | 3.9350 | [2.850862163012679, 3.266196584250787] |
| random_same_k_1 | 4 | 0.2022 | 1.1284 | 10.4247 | [1.0159876084636055, 1.2510146784286358] |
| random_same_k_2 | 4 | 2.0302 | 0.9200 | 4.5151 | [1.9144388713918399, 2.163423357230903] |
| random_same_k_3 | 4 | 2.0302 | 0.9200 | 4.5151 | [1.9144388713918399, 2.163423357230903] |
| random_same_k_4 | 4 | 0.2022 | 1.1284 | 10.4247 | [1.0159876084636055, 1.2510146784286358] |
| validation_best_random_same_k | 4 | 0.2022 | 1.1284 | 10.4247 | [1.0159876084636055, 1.2510146784286358] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.22841409155787126, [0.20626719080047112, 0.24741888860852868]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.09125053201258504, [0.07800236347283644, 0.10394878452254465]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
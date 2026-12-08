# Conditional group sufficiency and necessity

Motif: `obqa_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 11), (6, 'down_proj', 5), (6, 'down_proj', 9), (6, 'down_proj', 12)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.6162 | 0.2359 | 1.1680 | [0.5794439507039144, 0.6562975778458281] |
| original_graph | 4 | 0.6162 | 0.2359 | 1.1680 | [0.5794439507039144, 0.6562975778458281] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.1157 | [0.0, 0.0] |
| best_single | 1 | 0.8954 | 0.4040 | 1.7676 | [0.8655040405993817, 0.9287895846794418] |
| singleton_ranking_same_k | 4 | 1.0826 | 0.5313 | 0.6382 | [1.010581661309529, 1.148989286666118] |
| greedy_same_k | 4 | 0.8269 | 0.4181 | 1.6533 | [0.7882124492205306, 0.8629840287799275] |
| unrestricted_same_k | 4 | 0.6162 | 0.2359 | 1.1680 | [0.5794439507039144, 0.6562975778458281] |
| random_same_k_0 | 4 | 0.9825 | 0.6069 | 1.3505 | [0.909440059464702, 1.0614590881442758] |
| random_same_k_1 | 4 | 0.6675 | 0.1524 | 1.4179 | [0.6221646563236831, 0.7170508359237133] |
| random_same_k_2 | 4 | 0.8941 | 0.3506 | 0.8655 | [0.8573572866978788, 0.9397528452308351] |
| random_same_k_3 | 4 | 0.8941 | 0.3506 | 0.8655 | [0.8573572866978788, 0.9397528452308351] |
| random_same_k_4 | 4 | 0.6675 | 0.1524 | 1.4179 | [0.6221646563236831, 0.7170508359237133] |
| validation_best_random_same_k | 4 | 0.6675 | 0.1524 | 1.4179 | [0.6221646563236831, 0.7170508359237133] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.6814267523457502, [0.6299195344600346, 0.738675212140662]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.6814267523457502, [0.6299195344600346, 0.738675212140662]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
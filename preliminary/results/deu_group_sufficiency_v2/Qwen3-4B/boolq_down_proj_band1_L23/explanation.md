# Conditional group sufficiency and necessity

Motif: `boolq_down_proj_band1_L23`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(22, 'up_proj', 0), (22, 'up_proj', 9), (22, 'up_proj', 5), (22, 'down_proj', 1)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.4593 | 0.4067 | 0.4889 | [0.35834439655701333, 0.5743524807354251] |
| original_graph | 4 | 0.4593 | 0.4067 | 0.4889 | [0.35834439655701333, 0.5743524807354251] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.3127 | [0.0, 0.0] |
| best_single | 1 | 0.6574 | 0.6180 | 0.2665 | [0.5674905311747447, 0.7530662469357795] |
| singleton_ranking_same_k | 4 | 0.4593 | 0.4067 | 0.4889 | [0.35834439655701333, 0.5743524807354251] |
| greedy_same_k | 4 | 0.4593 | 0.4067 | 0.4889 | [0.35834439655701333, 0.5743524807354251] |
| unrestricted_same_k | 4 | 0.3499 | 0.3093 | 0.3616 | [0.3003465405485241, 0.3966742143948244] |
| random_same_k_0 | 4 | 0.8565 | 0.8243 | 0.3409 | [0.7352397252559714, 0.971685914123533] |
| random_same_k_1 | 4 | 0.5388 | 0.6356 | 0.4278 | [0.5272949438216759, 0.742837495102725] |
| random_same_k_2 | 4 | 0.3856 | 0.3622 | 0.4030 | [0.31702692580983993, 0.44213264960612586] |
| random_same_k_3 | 4 | 0.3856 | 0.3622 | 0.4030 | [0.31702692580983993, 0.44213264960612586] |
| random_same_k_4 | 4 | 0.5388 | 0.6356 | 0.4278 | [0.5272949438216759, 0.742837495102725] |
| validation_best_random_same_k | 4 | 0.3856 | 0.3622 | 0.4030 | [0.31702692580983993, 0.44213264960612586] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.30541652997658075, [0.2516226242549438, 0.36599748288619177]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.30541652997658075, [0.24891805477475681, 0.3639197797126057]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
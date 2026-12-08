# Conditional group sufficiency and necessity

Motif: `obqa_down_proj_band1_L23`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(22, 'down_proj', 1), (22, 'up_proj', 7), (22, 'down_proj', 20), (22, 'up_proj', 11)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.6962 | 0.6485 | 0.9714 | [0.5847248400131209, 0.8218617467713021] |
| original_graph | 4 | 0.6962 | 0.6485 | 0.9714 | [0.5847248400131209, 0.8218617467713021] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.9196 | [0.0, 0.0] |
| best_single | 1 | 0.6974 | 0.6847 | 0.1807 | [0.6642597809542397, 0.7423905314969087] |
| singleton_ranking_same_k | 4 | 0.8774 | 0.7373 | 0.3476 | [0.7710576784901548, 0.9863849559984648] |
| greedy_same_k | 4 | 0.8774 | 0.7373 | 0.3476 | [0.7710576784901548, 0.9863849559984648] |
| unrestricted_same_k | 4 | 0.3917 | 0.4081 | 0.9348 | [0.3293017751769022, 0.5192124552702363] |
| random_same_k_0 | 4 | 1.5201 | 1.2379 | 0.5310 | [1.4095517640468167, 1.6632570610180826] |
| random_same_k_1 | 4 | 0.3917 | 0.4081 | 0.9348 | [0.3293017751769022, 0.5192124552702363] |
| random_same_k_2 | 4 | 1.1429 | 0.7803 | 0.4718 | [1.0266420992783534, 1.279555070198399] |
| random_same_k_3 | 4 | 1.1429 | 0.7803 | 0.4718 | [1.0266420992783534, 1.279555070198399] |
| random_same_k_4 | 4 | 0.3917 | 0.4081 | 0.9348 | [0.3293017751769022, 0.5192124552702363] |
| validation_best_random_same_k | 4 | 0.3917 | 0.4081 | 0.9348 | [0.3293017751769022, 0.5192124552702363] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.6324525604262218, [0.5927576175985565, 0.6747007860770603]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.6324525604262218, [0.5908792290893502, 0.6747007860770603]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
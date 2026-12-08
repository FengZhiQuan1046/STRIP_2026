# Conditional group sufficiency and necessity

Motif: `boolq_up_proj_band2_L38`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(37, 'up_proj', 2), (37, 'up_proj', 3), (37, 'down_proj', 1), (37, 'down_proj', 5119)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1243 | 0.1341 | 0.3865 | [0.10695789893717086, 0.16985111965340915] |
| original_graph | 4 | 0.1243 | 0.1341 | 0.3865 | [0.10695789893717086, 0.16985111965340915] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.4131 | [0.0, 0.0] |
| best_single | 1 | 0.4640 | 0.4393 | 0.2378 | [0.3759530892519329, 0.5794893894723476] |
| singleton_ranking_same_k | 4 | 0.6938 | 0.6664 | 0.3492 | [0.518454832228079, 0.9400248398086773] |
| greedy_same_k | 4 | 0.3323 | 0.4564 | 0.3384 | [0.311080522422767, 0.6750809153282487] |
| unrestricted_same_k | 4 | 0.1243 | 0.1341 | 0.3865 | [0.10695789893717086, 0.16985111965340915] |
| random_same_k_0 | 4 | 1.3477 | 1.3372 | 0.3724 | [1.1853691300703328, 1.5837181331256618] |
| random_same_k_1 | 4 | 0.3443 | 0.2863 | 0.2777 | [0.25803397245020865, 0.40554309701016056] |
| random_same_k_2 | 4 | 0.9411 | 0.6663 | 0.4543 | [0.8118640211397775, 1.1619917122659928] |
| random_same_k_3 | 4 | 0.9411 | 0.6663 | 0.4543 | [0.8118640211397775, 1.1619917122659928] |
| random_same_k_4 | 4 | 0.3443 | 0.2863 | 0.2777 | [0.25803397245020865, 0.40554309701016056] |
| validation_best_random_same_k | 4 | 0.3443 | 0.2863 | 0.2777 | [0.25803397245020865, 0.40554309701016056] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.3527180314028945, [0.25654540968238093, 0.4090527240693957]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.31702840636300206, [0.23727077206584818, 0.3916374475524191]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
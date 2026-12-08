# Conditional group sufficiency and necessity

Motif: `boolq_up_proj_band1_L19`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(18, 'up_proj', 11), (18, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.2600 | 0.2090 | 0.4385 | [0.19756752214080553, 0.33001730372908233] |
| original_graph | 4 | 0.2695 | 0.3549 | 0.3851 | [0.30258630122842717, 0.41218606433564803] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.3204 | [0.0, 0.0] |
| best_single | 1 | 0.5893 | 0.4726 | 0.2027 | [0.5264559100621911, 0.6487757804863112] |
| singleton_ranking_same_k | 2 | 0.6797 | 0.5389 | 0.1906 | [0.5856232895447799, 0.7716992589959845] |
| greedy_same_k | 2 | 0.2600 | 0.2090 | 0.4385 | [0.19756752214080553, 0.33001730372908233] |
| unrestricted_same_k | 2 | 0.2600 | 0.2090 | 0.4385 | [0.19756752214080553, 0.33001730372908233] |
| random_same_k_0 | 2 | 1.0522 | 1.0278 | 0.1476 | [1.0213152819343996, 1.0806408648198056] |
| random_same_k_1 | 2 | 0.2600 | 0.2090 | 0.4385 | [0.19756752214080553, 0.33001730372908233] |
| random_same_k_2 | 2 | 0.9479 | 0.9462 | 0.2081 | [0.918098484390453, 0.9803741813511371] |
| random_same_k_3 | 2 | 0.9479 | 0.9462 | 0.2081 | [0.918098484390453, 0.9803741813511371] |
| random_same_k_4 | 2 | 0.2600 | 0.2090 | 0.4385 | [0.19756752214080553, 0.33001730372908233] |
| validation_best_random_same_k | 2 | 0.2600 | 0.2090 | 0.4385 | [0.19756752214080553, 0.33001730372908233] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.5892655994251833, [0.5264559100621911, 0.6487757804863112]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.5892655994251833, [0.5264559100621911, 0.6487757804863112]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
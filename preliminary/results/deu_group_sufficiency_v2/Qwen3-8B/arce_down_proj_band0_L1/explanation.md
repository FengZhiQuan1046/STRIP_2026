# Conditional group sufficiency and necessity

Motif: `arce_down_proj_band0_L1`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(0, 'down_proj', 0), (0, 'up_proj', 0), (0, 'up_proj', 15), (0, 'up_proj', 67)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0064 | 0.2311 | 12.1837 | [0.19665551208070128, 0.2653278954925101] |
| original_graph | 4 | 0.0064 | 0.2311 | 12.1837 | [0.19665551208070128, 0.2653278954925101] |
| all_pool | 6 | 0.0000 | 0.0000 | 12.1285 | [0.0, 0.0] |
| best_single | 1 | 0.0087 | 0.3056 | 12.1748 | [0.2670620948216045, 0.3418209186728623] |
| singleton_ranking_same_k | 4 | 0.0055 | 0.0526 | 12.1340 | [0.03893114180496869, 0.06517830950882024] |
| greedy_same_k | 4 | 0.0028 | 0.0668 | 12.1326 | [0.052662070218460096, 0.08256495934235752] |
| unrestricted_same_k | 4 | 0.0028 | 0.0668 | 12.1326 | [0.052662070218460096, 0.08256495934235752] |
| random_same_k_0 | 4 | 0.7750 | 1.0068 | 4.2944 | [1.0054323356310073, 1.008661009978426] |
| random_same_k_1 | 4 | 0.0023 | 0.0251 | 12.2701 | [0.019836813958217927, 0.03094492152153844] |
| random_same_k_2 | 4 | 0.7207 | 1.0048 | 4.8246 | [1.002945298854293, 1.007340404804065] |
| random_same_k_3 | 4 | 0.7207 | 1.0048 | 4.8246 | [1.002945298854293, 1.007340404804065] |
| random_same_k_4 | 4 | 0.0023 | 0.0251 | 12.2701 | [0.019836813958217927, 0.03094492152153844] |
| validation_best_random_same_k | 4 | 0.0023 | 0.0251 | 12.2701 | [0.019836813958217927, 0.03094492152153844] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.2266517940520156, [0.18782279311467537, 0.2633973182663607]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.006698155564453014, [0.005048398637749614, 0.008026001069279157]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
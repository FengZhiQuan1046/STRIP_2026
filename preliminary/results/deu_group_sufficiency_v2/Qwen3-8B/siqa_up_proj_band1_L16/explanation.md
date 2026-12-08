# Conditional group sufficiency and necessity

Motif: `siqa_up_proj_band1_L16`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(15, 'down_proj', 0), (15, 'up_proj', 17), (15, 'down_proj', 166), (15, 'up_proj', 49)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1323 | 0.1636 | 0.4195 | [0.13560421596059624, 0.19862481175968785] |
| original_graph | 4 | 0.1323 | 0.1636 | 0.4195 | [0.13560421596059624, 0.19862481175968785] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.4285 | [0.0, 0.0] |
| best_single | 1 | 0.3639 | 0.4504 | 0.3153 | [0.41254946947778287, 0.49415628533026323] |
| singleton_ranking_same_k | 4 | 0.2365 | 0.3398 | 0.3836 | [0.29458103150200554, 0.3905430471534702] |
| greedy_same_k | 4 | 0.1319 | 0.2194 | 0.3396 | [0.19002920258184428, 0.2545223650699666] |
| unrestricted_same_k | 4 | 0.1323 | 0.1636 | 0.4195 | [0.13560421596059624, 0.19862481175968785] |
| random_same_k_0 | 4 | 1.1833 | 1.0796 | 0.2408 | [1.1354459623576691, 1.2385140163749044] |
| random_same_k_1 | 4 | 0.2807 | 0.3070 | 0.4030 | [0.27551753913004723, 0.3444604453144931] |
| random_same_k_2 | 4 | 1.0760 | 0.9881 | 0.2845 | [1.0367586449422308, 1.1206110272417216] |
| random_same_k_3 | 4 | 1.0760 | 0.9881 | 0.2845 | [1.0367586449422308, 1.1206110272417216] |
| random_same_k_4 | 4 | 0.2807 | 0.3070 | 0.4030 | [0.27551753913004723, 0.3444604453144931] |
| validation_best_random_same_k | 4 | 0.2807 | 0.3070 | 0.4030 | [0.27551753913004723, 0.3444604453144931] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.28513099948572596, [0.2526560255276774, 0.32536427329143475]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.18230534707734564, [0.15620863582108227, 0.2099965172943599]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `obqa_down_proj_band1_L18`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(17, 'down_proj', 0), (17, 'up_proj', 12)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.1291 | 0.1566 | 0.5206 | [0.12860045628312095, 0.19012544467093861] |
| original_graph | 4 | 0.0873 | 0.1194 | 0.5569 | [0.09895253736746373, 0.13878736697621755] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.5872 | [0.0, 0.0] |
| best_single | 1 | 0.2614 | 0.3074 | 0.5458 | [0.2702662117102253, 0.3438589840123027] |
| singleton_ranking_same_k | 2 | 0.2484 | 0.3308 | 0.5337 | [0.2964012508624088, 0.368768025366746] |
| greedy_same_k | 2 | 0.1291 | 0.1566 | 0.5206 | [0.12860045628312095, 0.19012544467093861] |
| unrestricted_same_k | 2 | 0.1291 | 0.1566 | 0.5206 | [0.12860045628312095, 0.19012544467093861] |
| random_same_k_0 | 2 | 0.9494 | 0.9204 | 0.1428 | [0.931035840672885, 0.9636486483433087] |
| random_same_k_1 | 2 | 0.2551 | 0.2518 | 0.5614 | [0.22797628638603742, 0.28744824400271907] |
| random_same_k_2 | 2 | 0.9443 | 0.8425 | 0.2322 | [0.9176965015524724, 0.9673777418498543] |
| random_same_k_3 | 2 | 0.9443 | 0.8425 | 0.2322 | [0.9176965015524724, 0.9673777418498543] |
| random_same_k_4 | 2 | 0.2551 | 0.2518 | 0.5614 | [0.22797628638603742, 0.28744824400271907] |
| validation_best_random_same_k | 2 | 0.2551 | 0.2518 | 0.5614 | [0.22797628638603742, 0.28744824400271907] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.3073958839571413, [0.2702662117102253, 0.3438589840123027]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.2614100488367164, [0.22151156097953598, 0.2975052965554561]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
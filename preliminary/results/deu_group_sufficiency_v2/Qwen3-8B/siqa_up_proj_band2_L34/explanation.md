# Conditional group sufficiency and necessity

Motif: `siqa_up_proj_band2_L34`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(33, 'up_proj', 0), (33, 'up_proj', 2), (33, 'down_proj', 4087)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1345 | 0.0966 | 1.5766 | [0.11340941998963686, 0.15656413702918678] |
| original_graph | 4 | 0.0310 | 0.0441 | 1.4270 | [0.038796067529716836, 0.050089670014296296] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.4087 | [0.0, 0.0] |
| best_single | 1 | 0.5027 | 0.5296 | 1.4962 | [0.4868409924793475, 0.5768614286725424] |
| singleton_ranking_same_k | 3 | 0.1345 | 0.0966 | 1.5766 | [0.11340941998963686, 0.15656413702918678] |
| greedy_same_k | 3 | 0.1345 | 0.0966 | 1.5766 | [0.11340941998963686, 0.15656413702918678] |
| unrestricted_same_k | 3 | 0.1345 | 0.0966 | 1.5766 | [0.11340941998963686, 0.15656413702918678] |
| random_same_k_0 | 3 | 0.7024 | 0.8378 | 0.2671 | [0.8212907114240267, 0.8515427810060022] |
| random_same_k_1 | 3 | 0.2782 | 0.2525 | 1.4053 | [0.2457706840149243, 0.31134656292273555] |
| random_same_k_2 | 3 | 0.5407 | 0.6163 | 0.2559 | [0.570358536342138, 0.6545902605778762] |
| random_same_k_3 | 3 | 0.2654 | 0.3528 | 1.5059 | [0.32476511222880333, 0.3868832782265455] |
| random_same_k_4 | 3 | 0.2782 | 0.2525 | 1.4053 | [0.2457706840149243, 0.31134656292273555] |
| validation_best_random_same_k | 3 | 0.2782 | 0.2525 | 1.4053 | [0.2457706840149243, 0.31134656292273555] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.303485699443792, [0.2730674085371158, 0.3373557886432398]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.2572921629192158, [0.23093904287885705, 0.28996968977445164]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
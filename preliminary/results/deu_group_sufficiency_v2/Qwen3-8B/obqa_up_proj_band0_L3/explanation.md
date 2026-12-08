# Conditional group sufficiency and necessity

Motif: `obqa_up_proj_band0_L3`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(2, 'up_proj', 0), (2, 'down_proj', 0), (2, 'up_proj', 12), (2, 'up_proj', 5)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3713 | 0.7127 | 6.9748 | [0.6424017987506631, 0.7838497715382703] |
| original_graph | 4 | 0.3713 | 0.7127 | 6.9748 | [0.6424017987506631, 0.7838497715382703] |
| all_pool | 6 | 0.0000 | 0.0000 | 4.6393 | [0.0, 0.0] |
| best_single | 1 | 0.7705 | 0.8057 | 3.7016 | [0.7628100421779913, 0.8485170027862345] |
| singleton_ranking_same_k | 4 | 0.6657 | 1.6293 | 5.3214 | [1.514114354902468, 1.739333745985837] |
| greedy_same_k | 4 | 1.0060 | 0.8254 | 8.0560 | [0.9059079481670673, 1.1138280068633772] |
| unrestricted_same_k | 4 | 0.5270 | 0.3701 | 3.2145 | [0.4951689724282587, 0.5602461187466983] |
| random_same_k_0 | 4 | 1.1131 | 1.3244 | 4.7228 | [1.213559874550907, 1.4260528489647284] |
| random_same_k_1 | 4 | 0.5270 | 0.3701 | 3.2145 | [0.4951689724282587, 0.5602461187466983] |
| random_same_k_2 | 4 | 0.9390 | 2.1985 | 5.3874 | [2.0676237982166374, 2.3410053928249726] |
| random_same_k_3 | 4 | 0.9390 | 2.1985 | 5.3874 | [2.0676237982166374, 2.3410053928249726] |
| random_same_k_4 | 4 | 0.5270 | 0.3701 | 3.2145 | [0.4951689724282587, 0.5602461187466983] |
| validation_best_random_same_k | 4 | 0.5270 | 0.3701 | 3.2145 | [0.4951689724282587, 0.5602461187466983] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.7948415060885807, [0.7358813573768933, 0.8204076318624004]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.6244414901526315, [0.5851068477574348, 0.6633654127994028]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
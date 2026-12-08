# Conditional group sufficiency and necessity

Motif: `arce_up_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'up_proj', 10), (1, 'down_proj', 0), (1, 'up_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.0416 | 0.1229 | 6.2801 | [0.09522256282939894, 0.15681968843120606] |
| original_graph | 4 | 0.0999 | 0.2545 | 6.3717 | [0.2140188392440009, 0.2971602407386266] |
| all_pool | 6 | 0.0000 | 0.0000 | 6.5360 | [0.0, 0.0] |
| best_single | 1 | 0.2431 | 0.6346 | 11.9727 | [0.46290579573807644, 0.8260163406846148] |
| singleton_ranking_same_k | 3 | 0.1432 | 1.0960 | 14.2770 | [0.8216507297833483, 1.405606838641065] |
| greedy_same_k | 3 | 0.0416 | 0.1229 | 6.2801 | [0.09522256282939894, 0.15681968843120606] |
| unrestricted_same_k | 3 | 0.0416 | 0.1229 | 6.2801 | [0.09522256282939894, 0.15681968843120606] |
| random_same_k_0 | 3 | 0.9217 | 0.9918 | 1.4482 | [0.9842219511370628, 0.9972537322681116] |
| random_same_k_1 | 3 | 2.0288 | 0.8688 | 8.6602 | [1.7179332394551763, 2.38614914444766] |
| random_same_k_2 | 3 | 0.2390 | 0.8749 | 14.7738 | [0.6437333620008278, 1.1348930682252503] |
| random_same_k_3 | 3 | 0.0250 | 1.1746 | 12.8317 | [0.8924891706326906, 1.491376166738873] |
| random_same_k_4 | 3 | 2.0288 | 0.8688 | 8.6602 | [1.7179332394551763, 2.38614914444766] |
| validation_best_random_same_k | 3 | 0.2390 | 0.8749 | 14.7738 | [0.6437333620008278, 1.1348930682252503] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.14713456154082535, [0.12140151514069858, 0.19758436040162045]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.08630434585001834, [0.07411233900129895, 0.09439637336630942]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
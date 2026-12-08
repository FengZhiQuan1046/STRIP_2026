# Conditional group sufficiency and necessity

Motif: `obqa_down_proj_band0_L6`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(5, 'down_proj', 0), (5, 'up_proj', 10), (5, 'down_proj', 5), (5, 'up_proj', 8)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1639 | 0.1304 | 1.1830 | [0.14300735603568585, 0.1892966097004399] |
| original_graph | 4 | 0.1639 | 0.1304 | 1.1830 | [0.14300735603568585, 0.1892966097004399] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.1310 | [0.0, 0.0] |
| best_single | 1 | 0.9758 | 0.8748 | 0.3529 | [0.9438121329814082, 1.010287760463565] |
| singleton_ranking_same_k | 4 | 1.1611 | 0.9314 | 0.4472 | [1.095428141808008, 1.2357927549610335] |
| greedy_same_k | 4 | 0.1639 | 0.1304 | 1.1830 | [0.14300735603568585, 0.1892966097004399] |
| unrestricted_same_k | 4 | 0.1639 | 0.1304 | 1.1830 | [0.14300735603568585, 0.1892966097004399] |
| random_same_k_0 | 4 | 1.4324 | 1.0009 | 0.4016 | [1.361020735160015, 1.5208123195885876] |
| random_same_k_1 | 4 | 0.2576 | 0.4467 | 1.1799 | [0.40626683791439383, 0.495430591701733] |
| random_same_k_2 | 4 | 1.5128 | 0.9820 | 0.5978 | [1.4222117836036328, 1.6245617386496045] |
| random_same_k_3 | 4 | 1.5128 | 0.9820 | 0.5978 | [1.4222117836036328, 1.6245617386496045] |
| random_same_k_4 | 4 | 0.2576 | 0.4467 | 1.1799 | [0.40626683791439383, 0.495430591701733] |
| validation_best_random_same_k | 4 | 0.2576 | 0.4467 | 1.1799 | [0.40626683791439383, 0.495430591701733] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.42442432454642176, [0.38283296621465646, 0.47297471414477793]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.35778140612637943, [0.31822242479617197, 0.40362304231189]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
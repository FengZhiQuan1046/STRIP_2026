# Conditional group sufficiency and necessity

Motif: `hellaswag_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 3), (6, 'down_proj', 30), (6, 'down_proj', 19), (6, 'down_proj', 10)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.2308 | 0.1153 | 2.1142 | [0.17376221462934907, 0.2928093614886539] |
| original_graph | 4 | 0.2308 | 0.1153 | 2.1142 | [0.17376221462934907, 0.2928093614886539] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.8798 | [0.0, 0.0] |
| best_single | 1 | 0.6479 | 0.4461 | 1.2840 | [0.6231157734021676, 0.6765432016468584] |
| singleton_ranking_same_k | 4 | 0.6475 | 0.3199 | 2.7149 | [0.6062231891182268, 0.6941512063060373] |
| greedy_same_k | 4 | 0.2723 | 0.1975 | 2.2979 | [0.24354089665648884, 0.30047335160548544] |
| unrestricted_same_k | 4 | 0.2723 | 0.1975 | 2.2979 | [0.24354089665648884, 0.30047335160548544] |
| random_same_k_0 | 4 | 0.8874 | 0.9164 | 2.3491 | [0.875457298498309, 0.971165752862635] |
| random_same_k_1 | 4 | 0.6475 | 0.3199 | 2.7149 | [0.6062231891182268, 0.6941512063060373] |
| random_same_k_2 | 4 | 0.5570 | 0.2688 | 2.5299 | [0.5277163108659298, 0.5857097008239621] |
| random_same_k_3 | 4 | 0.5570 | 0.2688 | 2.5299 | [0.5277163108659298, 0.5857097008239621] |
| random_same_k_4 | 4 | 0.6475 | 0.3199 | 2.7149 | [0.6062231891182268, 0.6941512063060373] |
| validation_best_random_same_k | 4 | 0.5570 | 0.2688 | 2.5299 | [0.5277163108659298, 0.5857097008239621] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.3537197318110532, [0.32714465421576955, 0.3799862282318144]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.3537197318110532, [0.32714465421576955, 0.3799862282318144]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
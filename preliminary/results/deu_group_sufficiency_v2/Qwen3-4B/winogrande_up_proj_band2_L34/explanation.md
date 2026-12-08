# Conditional group sufficiency and necessity

Motif: `winogrande_up_proj_band2_L34`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(33, 'up_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 1 | 0.1724 | 0.1642 | 0.7639 | [0.15031784253748792, 0.19408878068054053] |
| original_graph | 4 | 0.0536 | 0.0719 | 0.4836 | [0.04299564817642852, 0.09505355991221864] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.4787 | [0.0, 0.0] |
| best_single | 1 | 0.1724 | 0.1642 | 0.7639 | [0.15031784253748792, 0.19408878068054053] |
| singleton_ranking_same_k | 1 | 0.1724 | 0.1642 | 0.7639 | [0.15031784253748792, 0.19408878068054053] |
| greedy_same_k | 1 | 0.1724 | 0.1642 | 0.7639 | [0.15031784253748792, 0.19408878068054053] |
| unrestricted_same_k | 1 | 0.1724 | 0.1642 | 0.7639 | [0.15031784253748792, 0.19408878068054053] |
| random_same_k_0 | 1 | 0.9984 | 1.0017 | 0.0136 | [0.9978985586678953, 1.005170565086628] |
| random_same_k_1 | 1 | 0.1724 | 0.1642 | 0.7639 | [0.15031784253748792, 0.19408878068054053] |
| random_same_k_2 | 1 | 0.9939 | 0.9515 | 0.0446 | [0.9873868076960368, 1.0016018757822804] |
| random_same_k_3 | 1 | 0.9939 | 0.9515 | 0.0446 | [0.9873868076960368, 1.0016018757822804] |
| random_same_k_4 | 1 | 0.1724 | 0.1642 | 0.7639 | [0.15031784253748792, 0.19408878068054053] |
| validation_best_random_same_k | 1 | 0.1724 | 0.1642 | 0.7639 | [0.15031784253748792, 0.19408878068054053] |

## Minimality audit

Proper nonempty subsets checked: 0
Smallest proper-subset joint error, with interval: None, None
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: None, None
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
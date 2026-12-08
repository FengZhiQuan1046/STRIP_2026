# Conditional group sufficiency and necessity

Motif: `arce_up_proj_band1_L16`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(15, 'down_proj', 0), (15, 'down_proj', 14), (15, 'up_proj', 9), (15, 'up_proj', 12)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0722 | 0.0871 | 0.6706 | [0.06122131615137642, 0.11094607392609084] |
| original_graph | 4 | 0.0722 | 0.0871 | 0.6706 | [0.06122131615137642, 0.11094607392609084] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6966 | [0.0, 0.0] |
| best_single | 1 | 0.5270 | 0.6704 | 0.5938 | [0.6055072677565967, 0.739519424286623] |
| singleton_ranking_same_k | 4 | 0.4300 | 0.5172 | 0.7132 | [0.464871341161778, 0.5756582100527476] |
| greedy_same_k | 4 | 0.0722 | 0.0871 | 0.6706 | [0.06122131615137642, 0.11094607392609084] |
| unrestricted_same_k | 4 | 0.0722 | 0.0871 | 0.6706 | [0.06122131615137642, 0.11094607392609084] |
| random_same_k_0 | 4 | 1.4818 | 1.3372 | 0.3347 | [1.409446831942394, 1.5546493050122463] |
| random_same_k_1 | 4 | 0.3152 | 0.3851 | 0.7386 | [0.3432080168343675, 0.43070637764611225] |
| random_same_k_2 | 4 | 1.3567 | 1.2118 | 0.3261 | [1.292714355305977, 1.422929704388313] |
| random_same_k_3 | 4 | 1.3567 | 1.2118 | 0.3261 | [1.292714355305977, 1.422929704388313] |
| random_same_k_4 | 4 | 0.3152 | 0.3851 | 0.7386 | [0.3432080168343675, 0.43070637764611225] |
| validation_best_random_same_k | 4 | 0.3152 | 0.3851 | 0.7386 | [0.3432080168343675, 0.43070637764611225] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.29536418910805806, [0.2524526571019796, 0.333890657427901]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.27067638890033857, [0.22932870927909585, 0.29818684674550755]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
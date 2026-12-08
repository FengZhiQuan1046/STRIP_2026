# Conditional group sufficiency and necessity

Motif: `obqa_down_proj_band0_L3`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(2, 'up_proj', 12), (2, 'up_proj', 0), (2, 'up_proj', 5), (2, 'up_proj', 69)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1756 | 0.7049 | 6.5000 | [0.6072655184649323, 0.8070422662666458] |
| original_graph | 4 | 0.1756 | 0.7049 | 6.5000 | [0.6072655184649323, 0.8070422662666458] |
| all_pool | 6 | 0.0000 | 0.0000 | 3.7868 | [0.0, 0.0] |
| best_single | 1 | 0.7873 | 0.7852 | 5.9833 | [0.7687128886106761, 0.8394009926160612] |
| singleton_ranking_same_k | 4 | 0.3948 | 0.6956 | 4.6077 | [0.5835916634307925, 0.7943024193840706] |
| greedy_same_k | 4 | 0.3948 | 0.6956 | 4.6077 | [0.5835916634307925, 0.7943024193840706] |
| unrestricted_same_k | 4 | 0.3307 | 0.3155 | 5.5789 | [0.3043205992814051, 0.3659669568462497] |
| random_same_k_0 | 4 | 0.7394 | 0.5659 | 5.4953 | [0.6852142888633124, 0.8065336173921267] |
| random_same_k_1 | 4 | 0.4389 | 0.7948 | 5.4995 | [0.7002832488521337, 0.9008832028387002] |
| random_same_k_2 | 4 | 0.6866 | 0.8593 | 6.3119 | [0.7715195972495438, 0.9607875684234656] |
| random_same_k_3 | 4 | 0.6866 | 0.8593 | 6.3119 | [0.7715195972495438, 0.9607875684234656] |
| random_same_k_4 | 4 | 0.4389 | 0.7948 | 5.4995 | [0.7002832488521337, 0.9008832028387002] |
| validation_best_random_same_k | 4 | 0.7394 | 0.5659 | 5.4953 | [0.6852142888633124, 0.8065336173921267] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.6470812112771404, [0.5539451776321316, 0.6742658892131017]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.36256434904151397, [0.31731140233714117, 0.40773731690632853]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `winogrande_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0), (1, 'up_proj', 5), (1, 'up_proj', 0), (1, 'down_proj', 2)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1042 | 0.2852 | 5.1906 | [0.22282021527769835, 0.36212595259848246] |
| original_graph | 4 | 0.1042 | 0.2852 | 5.1906 | [0.22282021527769835, 0.36212595259848246] |
| all_pool | 6 | 0.0000 | 0.0000 | 4.4225 | [0.0, 0.0] |
| best_single | 1 | 0.4744 | 0.4198 | 4.6570 | [0.4426266978402722, 0.5111966069066075] |
| singleton_ranking_same_k | 4 | 0.1042 | 0.2852 | 5.1906 | [0.22282021527769835, 0.36212595259848246] |
| greedy_same_k | 4 | 0.1009 | 0.2081 | 4.8036 | [0.1636322761525353, 0.2479431878340534] |
| unrestricted_same_k | 4 | 0.1009 | 0.2081 | 4.8036 | [0.1636322761525353, 0.2479431878340534] |
| random_same_k_0 | 4 | 0.7050 | 0.9145 | 4.3432 | [0.8873178049927123, 0.937519870670786] |
| random_same_k_1 | 4 | 0.1115 | 0.3397 | 4.9529 | [0.3204600576484863, 0.35995721751583437] |
| random_same_k_2 | 4 | 0.6957 | 0.5825 | 4.4702 | [0.6181599994438869, 0.7734147091708492] |
| random_same_k_3 | 4 | 0.6957 | 0.5825 | 4.4702 | [0.6181599994438869, 0.7734147091708492] |
| random_same_k_4 | 4 | 0.1115 | 0.3397 | 4.9529 | [0.3204600576484863, 0.35995721751583437] |
| validation_best_random_same_k | 4 | 0.1115 | 0.3397 | 4.9529 | [0.3204600576484863, 0.35995721751583437] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.21948294112469746, [0.17935991355849862, 0.2557539535726713]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.10487398014886683, [0.08393569209623913, 0.12939374752224123]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
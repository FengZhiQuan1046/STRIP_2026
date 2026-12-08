# Conditional group sufficiency and necessity

Motif: `boolq_up_proj_band1_L12`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(11, 'down_proj', 2), (11, 'up_proj', 4), (11, 'up_proj', 0), (11, 'up_proj', 1)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3354 | 0.3999 | 0.5295 | [0.31187397825185204, 0.5326095536700544] |
| original_graph | 4 | 0.3354 | 0.3999 | 0.5295 | [0.31187397825185204, 0.5326095536700544] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.4503 | [0.0, 0.0] |
| best_single | 1 | 1.1196 | 0.9216 | 0.2959 | [0.9239437584149398, 1.4340067693667184] |
| singleton_ranking_same_k | 4 | 2.0847 | 1.1799 | 0.2239 | [1.4889646049317566, 2.845042654023996] |
| greedy_same_k | 4 | 2.0847 | 1.1799 | 0.2239 | [1.4889646049317566, 2.845042654023996] |
| unrestricted_same_k | 4 | 0.3354 | 0.3999 | 0.5295 | [0.31187397825185204, 0.5326095536700544] |
| random_same_k_0 | 4 | 2.0629 | 1.1552 | 0.3123 | [1.5127775062448219, 2.7772058014940186] |
| random_same_k_1 | 4 | 0.4012 | 0.9871 | 0.4262 | [0.7897274620129902, 1.2888445454022794] |
| random_same_k_2 | 4 | 2.7922 | 1.8848 | 0.3980 | [2.108884503638488, 3.770662517353355] |
| random_same_k_3 | 4 | 2.7922 | 1.8848 | 0.3980 | [2.108884503638488, 3.770662517353355] |
| random_same_k_4 | 4 | 0.4012 | 0.9871 | 0.4262 | [0.7897274620129902, 1.2888445454022794] |
| validation_best_random_same_k | 4 | 0.4012 | 0.9871 | 0.4262 | [0.7897274620129902, 1.2888445454022794] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 1.0459265462625562, [0.817436313022096, 1.3053486380652315]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.4664006389035271, [0.3519220904282153, 0.633598552316708]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
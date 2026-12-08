# Conditional group sufficiency and necessity

Motif: `boolq_down_proj_band1_L18`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(17, 'down_proj', 0), (17, 'down_proj', 2)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.1000 | 0.1084 | 2.8716 | [0.08999074501650384, 0.1280958522453427] |
| original_graph | 4 | 0.0609 | 0.0731 | 2.8358 | [0.05678164236443976, 0.09127405847376967] |
| all_pool | 6 | 0.0000 | 0.0000 | 2.5885 | [0.0, 0.0] |
| best_single | 1 | 0.3287 | 0.3024 | 2.6807 | [0.30642704689289096, 0.3503198525885923] |
| singleton_ranking_same_k | 2 | 0.1000 | 0.1084 | 2.8716 | [0.08999074501650384, 0.1280958522453427] |
| greedy_same_k | 2 | 0.1000 | 0.1084 | 2.8716 | [0.08999074501650384, 0.1280958522453427] |
| unrestricted_same_k | 2 | 0.1000 | 0.1084 | 2.8716 | [0.08999074501650384, 0.1280958522453427] |
| random_same_k_0 | 2 | 0.9993 | 1.0637 | 0.4294 | [1.0546606521215258, 1.0739477803340027] |
| random_same_k_1 | 2 | 0.1000 | 0.1084 | 2.8716 | [0.08999074501650384, 0.1280958522453427] |
| random_same_k_2 | 2 | 0.9505 | 0.9619 | 0.3066 | [0.9533409097688833, 0.9702178545309771] |
| random_same_k_3 | 2 | 0.9505 | 0.9619 | 0.3066 | [0.9533409097688833, 0.9702178545309771] |
| random_same_k_4 | 2 | 0.1000 | 0.1084 | 2.8716 | [0.08999074501650384, 0.1280958522453427] |
| validation_best_random_same_k | 2 | 0.1000 | 0.1084 | 2.8716 | [0.08999074501650384, 0.1280958522453427] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.32874370936589087, [0.30642704689289096, 0.3503198525885923]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.32874370936589087, [0.30642704689289096, 0.3503198525885923]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
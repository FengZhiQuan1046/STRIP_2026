# Conditional group sufficiency and necessity

Motif: `siqa_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 1), (6, 'down_proj', 2), (6, 'up_proj', 0), (6, 'up_proj', 4)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.4874 | 0.2255 | 3.7929 | [0.47789319913801165, 0.49818522001225624] |
| original_graph | 4 | 0.4874 | 0.2255 | 3.7929 | [0.47789319913801165, 0.49818522001225624] |
| all_pool | 6 | 0.0000 | 0.0000 | 3.1607 | [0.0, 0.0] |
| best_single | 1 | 0.7404 | 0.4071 | 2.2543 | [0.7161279283876436, 0.7641629520510521] |
| singleton_ranking_same_k | 4 | 0.3999 | 0.1059 | 3.0511 | [0.3891093231260404, 0.41210279443710096] |
| greedy_same_k | 4 | 0.0794 | 0.2855 | 2.5915 | [0.277359720347516, 0.2940264425613475] |
| unrestricted_same_k | 4 | 0.0794 | 0.2855 | 2.5915 | [0.277359720347516, 0.2940264425613475] |
| random_same_k_0 | 4 | 0.7765 | 0.4474 | 4.0756 | [0.765887429136796, 0.7882764549263861] |
| random_same_k_1 | 4 | 0.2967 | 0.1845 | 3.2374 | [0.2885503751788348, 0.3034770019967951] |
| random_same_k_2 | 4 | 0.7042 | 0.2867 | 4.0783 | [0.6954487255530754, 0.7131145780337912] |
| random_same_k_3 | 4 | 0.7042 | 0.2867 | 4.0783 | [0.6954487255530754, 0.7131145780337912] |
| random_same_k_4 | 4 | 0.2967 | 0.1845 | 3.2374 | [0.2885503751788348, 0.3034770019967951] |
| validation_best_random_same_k | 4 | 0.2967 | 0.1845 | 3.2374 | [0.2885503751788348, 0.3034770019967951] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.4836336521362335, [0.47403927102344123, 0.4943588552298028]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.4836336521362335, [0.47403927102344123, 0.4943588552298028]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `piqa_up_proj_band2_L33`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(32, 'up_proj', 0), (32, 'up_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.1473 | 0.1161 | 0.3313 | [0.13273563327681256, 0.1624688882754629] |
| original_graph | 4 | 0.0278 | 0.0334 | 0.3759 | [0.027393885147413692, 0.03914181476237949] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.3797 | [0.0, 0.0] |
| best_single | 1 | 0.4876 | 0.4793 | 0.1997 | [0.4663220632660117, 0.5092504159656415] |
| singleton_ranking_same_k | 2 | 0.1473 | 0.1161 | 0.3313 | [0.13273563327681256, 0.1624688882754629] |
| greedy_same_k | 2 | 0.1473 | 0.1161 | 0.3313 | [0.13273563327681256, 0.1624688882754629] |
| unrestricted_same_k | 2 | 0.1473 | 0.1161 | 0.3313 | [0.13273563327681256, 0.1624688882754629] |
| random_same_k_0 | 2 | 0.9945 | 0.9329 | 0.0548 | [0.9871074508878799, 1.0022633898480848] |
| random_same_k_1 | 2 | 0.4168 | 0.3839 | 0.2491 | [0.38621534775921545, 0.44393598876120555] |
| random_same_k_2 | 2 | 0.6147 | 0.5885 | 0.1694 | [0.5888649499799581, 0.6426447491119098] |
| random_same_k_3 | 2 | 0.6147 | 0.5885 | 0.1694 | [0.5888649499799581, 0.6426447491119098] |
| random_same_k_4 | 2 | 0.4168 | 0.3839 | 0.2491 | [0.38621534775921545, 0.44393598876120555] |
| validation_best_random_same_k | 2 | 0.4168 | 0.3839 | 0.2491 | [0.38621534775921545, 0.44393598876120555] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.4875763642312188, [0.4663220632660117, 0.5092504159656415]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.4875763642312188, [0.4662190337766431, 0.5092504159656415]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
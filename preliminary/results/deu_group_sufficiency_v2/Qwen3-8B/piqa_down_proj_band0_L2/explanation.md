# Conditional group sufficiency and necessity

Motif: `piqa_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0), (1, 'up_proj', 0), (1, 'up_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.0272 | 0.1888 | 8.1820 | [0.15947273678121346, 0.21995673749668515] |
| original_graph | 3 | 0.0272 | 0.1888 | 8.1820 | [0.15947273678121346, 0.21995673749668515] |
| all_pool | 5 | 0.0000 | 0.0000 | 8.3493 | [0.0, 0.0] |
| best_single | 1 | 0.2613 | 0.2689 | 6.6427 | [0.2405208257796385, 0.33423232930238966] |
| singleton_ranking_same_k | 3 | 0.2276 | 0.8760 | 9.5275 | [0.7825630157887954, 0.975651762135374] |
| greedy_same_k | 3 | 0.2335 | 0.3255 | 7.8210 | [0.2717102161523983, 0.3822231793518448] |
| unrestricted_same_k | 3 | 0.0272 | 0.1888 | 8.1820 | [0.15947273678121346, 0.21995673749668515] |
| random_same_k_0 | 3 | 1.5723 | 0.8442 | 3.1528 | [1.4861368279199403, 1.6845417924245096] |
| random_same_k_1 | 3 | 0.0272 | 0.1888 | 8.1820 | [0.15947273678121346, 0.21995673749668515] |
| random_same_k_2 | 3 | 1.0936 | 0.7929 | 3.3543 | [1.057631353575707, 1.139651564551345] |
| random_same_k_3 | 3 | 0.2276 | 0.8760 | 9.5275 | [0.7825630157887954, 0.975651762135374] |
| random_same_k_4 | 3 | 0.0272 | 0.1888 | 8.1820 | [0.15947273678121346, 0.21995673749668515] |
| validation_best_random_same_k | 3 | 0.0272 | 0.1888 | 8.1820 | [0.15947273678121346, 0.21995673749668515] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.26890762797632756, [0.2405208257796385, 0.33423232930238966]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.06797813887181574, [0.05941661444132233, 0.07828263958076027]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
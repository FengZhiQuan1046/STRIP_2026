# Conditional group sufficiency and necessity

Motif: `siqa_up_proj_band2_L38`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(37, 'down_proj', 1), (37, 'up_proj', 2), (37, 'up_proj', 0), (37, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0527 | 0.0528 | 0.2664 | [0.04483263165723216, 0.06627748867923766] |
| original_graph | 4 | 0.0527 | 0.0528 | 0.2664 | [0.04483263165723216, 0.06627748867923766] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.2733 | [0.0, 0.0] |
| best_single | 1 | 0.6507 | 0.5724 | 0.2036 | [0.6211317225681291, 0.6788263089431633] |
| singleton_ranking_same_k | 4 | 0.5096 | 0.2207 | 0.3512 | [0.46420341443767055, 0.5671150847569849] |
| greedy_same_k | 4 | 0.0527 | 0.0528 | 0.2664 | [0.04483263165723216, 0.06627748867923766] |
| unrestricted_same_k | 4 | 0.0527 | 0.0528 | 0.2664 | [0.04483263165723216, 0.06627748867923766] |
| random_same_k_0 | 4 | 0.6768 | 0.6085 | 0.2092 | [0.6449723716682987, 0.7087732043021223] |
| random_same_k_1 | 4 | 0.3056 | 0.1306 | 0.3113 | [0.2733612318433304, 0.3340054057452782] |
| random_same_k_2 | 4 | 0.5780 | 0.1148 | 0.2801 | [0.5366205644054644, 0.6333732076072222] |
| random_same_k_3 | 4 | 0.5780 | 0.1148 | 0.2801 | [0.5366205644054644, 0.6333732076072222] |
| random_same_k_4 | 4 | 0.3056 | 0.1306 | 0.3113 | [0.2733612318433304, 0.3340054057452782] |
| validation_best_random_same_k | 4 | 0.3056 | 0.1306 | 0.3113 | [0.2733612318433304, 0.3340054057452782] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.3083065108006783, [0.27704776608092196, 0.3372822928619054]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.3083065108006783, [0.27704776608092196, 0.3372822928619054]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
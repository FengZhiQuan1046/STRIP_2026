# Conditional group sufficiency and necessity

Motif: `hellaswag_up_proj_band2_L35`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(34, 'up_proj', 1), (34, 'down_proj', 2557), (34, 'up_proj', 0), (34, 'down_proj', 2558)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0313 | 0.0947 | 2.4377 | [0.07737382774142394, 0.11484341323535659] |
| original_graph | 4 | 0.0313 | 0.0947 | 2.4377 | [0.07737382774142394, 0.11484341323535659] |
| all_pool | 6 | 0.0000 | 0.0000 | 2.4533 | [0.0, 0.0] |
| best_single | 1 | 0.5539 | 0.7108 | 0.9025 | [0.6628360406322024, 0.768227468781647] |
| singleton_ranking_same_k | 4 | 0.2476 | 0.0951 | 2.4677 | [0.22598555729656253, 0.2735090743123731] |
| greedy_same_k | 4 | 0.0313 | 0.0947 | 2.4377 | [0.07737382774142394, 0.11484341323535659] |
| unrestricted_same_k | 4 | 0.0313 | 0.0947 | 2.4377 | [0.07737382774142394, 0.11484341323535659] |
| random_same_k_0 | 4 | 0.9021 | 1.0411 | 0.4798 | [1.0205998991380862, 1.0605165841945425] |
| random_same_k_1 | 4 | 0.3204 | 0.3017 | 2.2094 | [0.28754027262624937, 0.36028349998634857] |
| random_same_k_2 | 4 | 0.6030 | 0.8477 | 2.0330 | [0.8202677258197156, 0.8780537323926183] |
| random_same_k_3 | 4 | 0.6030 | 0.8477 | 2.0330 | [0.8202677258197156, 0.8780537323926183] |
| random_same_k_4 | 4 | 0.3204 | 0.3017 | 2.2094 | [0.28754027262624937, 0.36028349998634857] |
| validation_best_random_same_k | 4 | 0.3204 | 0.3017 | 2.2094 | [0.28754027262624937, 0.36028349998634857] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.22888725404698743, [0.20587264411363365, 0.25513967777741237]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.22888725404698743, [0.20587264411363365, 0.25513967777741237]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
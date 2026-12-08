# Conditional group sufficiency and necessity

Motif: `arce_up_proj_band2_L30`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(29, 'up_proj', 1), (29, 'down_proj', 1), (29, 'down_proj', 0), (29, 'up_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1764 | 0.1951 | 0.4364 | [0.1697428864674221, 0.2304508911978424] |
| original_graph | 4 | 0.1764 | 0.1951 | 0.4364 | [0.1697428864674221, 0.2304508911978424] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.4235 | [0.0, 0.0] |
| best_single | 1 | 0.3597 | 0.3934 | 0.4916 | [0.3204434815133075, 0.4607451204637521] |
| singleton_ranking_same_k | 4 | 0.6599 | 0.3316 | 0.5925 | [0.5473923628114001, 0.7628075717115983] |
| greedy_same_k | 4 | 0.6599 | 0.3316 | 0.5925 | [0.5473923628114001, 0.7628075717115983] |
| unrestricted_same_k | 4 | 0.1764 | 0.1951 | 0.4364 | [0.1697428864674221, 0.2304508911978424] |
| random_same_k_0 | 4 | 0.8021 | 0.9477 | 0.1635 | [0.8843183484229532, 1.0019536262906907] |
| random_same_k_1 | 4 | 0.5277 | 0.7132 | 0.3598 | [0.6280612600466275, 0.7945655249190927] |
| random_same_k_2 | 4 | 0.8230 | 0.9813 | 0.1759 | [0.9141337170661652, 1.0508064384821938] |
| random_same_k_3 | 4 | 0.8230 | 0.9813 | 0.1759 | [0.9141337170661652, 1.0508064384821938] |
| random_same_k_4 | 4 | 0.5277 | 0.7132 | 0.3598 | [0.6280612600466275, 0.7945655249190927] |
| validation_best_random_same_k | 4 | 0.5277 | 0.7132 | 0.3598 | [0.6280612600466275, 0.7945655249190927] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.3933939268236377, [0.3204434815133075, 0.4607451204637521]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.3596702132857082, [0.2686434603495283, 0.43418390539569557]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
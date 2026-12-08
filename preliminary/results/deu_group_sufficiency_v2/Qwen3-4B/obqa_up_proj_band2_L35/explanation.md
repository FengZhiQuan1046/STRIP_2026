# Conditional group sufficiency and necessity

Motif: `obqa_up_proj_band2_L35`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(34, 'up_proj', 0), (34, 'down_proj', 0), (34, 'up_proj', 1), (34, 'down_proj', 2557)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1192 | 0.2580 | 1.4792 | [0.23147825870092706, 0.2857116426129057] |
| original_graph | 4 | 0.1192 | 0.2580 | 1.4792 | [0.23147825870092706, 0.2857116426129057] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.4803 | [0.0, 0.0] |
| best_single | 1 | 0.3274 | 0.2747 | 1.2685 | [0.2994384166098144, 0.36010217093897323] |
| singleton_ranking_same_k | 4 | 0.4385 | 0.2036 | 1.5390 | [0.4019329419402111, 0.4793134565572674] |
| greedy_same_k | 4 | 0.2640 | 0.3045 | 1.2401 | [0.2751646055631619, 0.3317669463001338] |
| unrestricted_same_k | 4 | 0.2386 | 0.1908 | 1.4405 | [0.21598912408126902, 0.2648003553781094] |
| random_same_k_0 | 4 | 1.2172 | 1.3624 | 0.4138 | [1.3210131310310391, 1.4134909408361422] |
| random_same_k_1 | 4 | 0.3262 | 0.3453 | 1.4431 | [0.31218371343406676, 0.3810750023344084] |
| random_same_k_2 | 4 | 0.8431 | 1.0282 | 0.5694 | [0.971932756515839, 1.0879888705868273] |
| random_same_k_3 | 4 | 0.8431 | 1.0282 | 0.5694 | [0.971932756515839, 1.0879888705868273] |
| random_same_k_4 | 4 | 0.3262 | 0.3453 | 1.4431 | [0.31218371343406676, 0.3810750023344084] |
| validation_best_random_same_k | 4 | 0.3262 | 0.3453 | 1.4431 | [0.31218371343406676, 0.3810750023344084] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.26344241911807786, [0.23248073349764142, 0.29192200460720885]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.2616011557897997, [0.22942434761432076, 0.2734568419600094]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
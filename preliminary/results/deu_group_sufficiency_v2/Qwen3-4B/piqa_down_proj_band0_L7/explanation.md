# Conditional group sufficiency and necessity

Motif: `piqa_down_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 16), (6, 'down_proj', 29), (6, 'down_proj', 22), (6, 'down_proj', 3)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 1.7658 | 0.5593 | 1.9493 | [1.6444408214424406, 1.8923110569907062] |
| original_graph | 4 | 1.7658 | 0.5593 | 1.9493 | [1.6444408214424406, 1.8923110569907062] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.7019 | [0.0, 0.0] |
| best_single | 1 | 1.0482 | 1.0894 | 0.2760 | [1.0748528901234098, 1.10640846972928] |
| singleton_ranking_same_k | 4 | 0.7774 | 0.8306 | 2.7518 | [0.7586577999181037, 0.9339988071149102] |
| greedy_same_k | 4 | 0.7774 | 0.8306 | 2.7518 | [0.7586577999181037, 0.9339988071149102] |
| unrestricted_same_k | 4 | 0.7774 | 0.8306 | 2.7518 | [0.7586577999181037, 0.9339988071149102] |
| random_same_k_0 | 4 | 2.5198 | 1.2040 | 0.9775 | [2.317172492135623, 2.7583401557835376] |
| random_same_k_1 | 4 | 0.9128 | 0.8229 | 3.3176 | [0.8538667543396974, 0.9873226365649437] |
| random_same_k_2 | 4 | 2.6811 | 1.1963 | 1.4306 | [2.4930538456497393, 2.8928775864603367] |
| random_same_k_3 | 4 | 2.6811 | 1.1963 | 1.4306 | [2.4930538456497393, 2.8928775864603367] |
| random_same_k_4 | 4 | 0.9128 | 0.8229 | 3.3176 | [0.8538667543396974, 0.9873226365649437] |
| validation_best_random_same_k | 4 | 0.9128 | 0.8229 | 3.3176 | [0.8538667543396974, 0.9873226365649437] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.7963623681115957, [0.7602397880035483, 0.8299401923310745]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.7963623681115957, [0.7592092902431502, 0.8294176331658504]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
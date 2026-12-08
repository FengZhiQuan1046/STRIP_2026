# Conditional group sufficiency and necessity

Motif: `obqa_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 1), (6, 'down_proj', 3), (6, 'down_proj', 4), (6, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0791 | 0.0860 | 10.0897 | [0.07855206685203844, 0.09479237666250535] |
| original_graph | 4 | 0.0791 | 0.0860 | 10.0897 | [0.07855206685203844, 0.09479237666250535] |
| all_pool | 6 | 0.0000 | 0.0000 | 8.8804 | [0.0, 0.0] |
| best_single | 1 | 0.3838 | 0.3231 | 7.8710 | [0.36298316599607316, 0.4040208422377127] |
| singleton_ranking_same_k | 4 | 0.4649 | 0.6478 | 12.1427 | [0.5861524205567584, 0.7182591417769315] |
| greedy_same_k | 4 | 0.3962 | 0.1987 | 13.4688 | [0.37347798272331706, 0.4172952074391611] |
| unrestricted_same_k | 4 | 0.0791 | 0.0860 | 10.0897 | [0.07855206685203844, 0.09479237666250535] |
| random_same_k_0 | 4 | 0.9627 | 0.7247 | 11.1990 | [0.9154849405176685, 1.0054816741038588] |
| random_same_k_1 | 4 | 0.4095 | 0.3329 | 6.2475 | [0.39030659260741146, 0.4321210306392827] |
| random_same_k_2 | 4 | 1.0664 | 0.7207 | 7.6988 | [1.0214877126085007, 1.1096106869331785] |
| random_same_k_3 | 4 | 1.0664 | 0.7207 | 7.6988 | [1.0214877126085007, 1.1096106869331785] |
| random_same_k_4 | 4 | 0.4095 | 0.3329 | 6.2475 | [0.39030659260741146, 0.4321210306392827] |
| validation_best_random_same_k | 4 | 0.4095 | 0.3329 | 6.2475 | [0.39030659260741146, 0.4321210306392827] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.37264775411357304, [0.3489020210649674, 0.393485985828197]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.37242147408402343, [0.3480268586480135, 0.3878583264202953]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
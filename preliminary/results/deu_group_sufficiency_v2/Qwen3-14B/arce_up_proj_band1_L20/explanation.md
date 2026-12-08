# Conditional group sufficiency and necessity

Motif: `arce_up_proj_band1_L20`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(19, 'down_proj', 0), (19, 'up_proj', 17), (19, 'down_proj', 3), (19, 'up_proj', 18)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.4764 | 0.6938 | 0.8205 | [0.5780163782857892, 0.8368225280779983] |
| original_graph | 4 | 0.4764 | 0.6938 | 0.8205 | [0.5780163782857892, 0.8368225280779983] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.7424 | [0.0, 0.0] |
| best_single | 1 | 0.9002 | 0.8260 | 0.3226 | [0.8339776575794131, 0.9848435785585068] |
| singleton_ranking_same_k | 4 | 1.1496 | 1.4706 | 1.0952 | [1.2455416827290133, 1.7262963742960353] |
| greedy_same_k | 4 | 1.1496 | 1.4706 | 1.0952 | [1.2455416827290133, 1.7262963742960353] |
| unrestricted_same_k | 4 | 0.2615 | 0.2986 | 0.6971 | [0.24298731890100725, 0.3602665051497794] |
| random_same_k_0 | 4 | 1.5689 | 1.3804 | 0.3089 | [1.4382526313462853, 1.7331664813438166] |
| random_same_k_1 | 4 | 0.2615 | 0.2986 | 0.6971 | [0.24298731890100725, 0.3602665051497794] |
| random_same_k_2 | 4 | 2.2963 | 2.0640 | 0.4668 | [2.039047641690948, 2.597077205501609] |
| random_same_k_3 | 4 | 2.2963 | 2.0640 | 0.4668 | [2.039047641690948, 2.597077205501609] |
| random_same_k_4 | 4 | 0.2615 | 0.2986 | 0.6971 | [0.24298731890100725, 0.3602665051497794] |
| validation_best_random_same_k | 4 | 0.2615 | 0.2986 | 0.6971 | [0.24298731890100725, 0.3602665051497794] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.6976229207715172, [0.5899935192860518, 0.822788541268688]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.5964355830325704, [0.5063651471246449, 0.6935011523935738]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
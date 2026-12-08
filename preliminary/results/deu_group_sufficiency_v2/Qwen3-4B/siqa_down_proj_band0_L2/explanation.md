# Conditional group sufficiency and necessity

Motif: `siqa_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0), (1, 'down_proj', 2), (1, 'down_proj', 1), (1, 'up_proj', 5)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3963 | 0.5351 | 3.4025 | [0.40460014937237887, 0.681579197974367] |
| original_graph | 4 | 0.3963 | 0.5351 | 3.4025 | [0.40460014937237887, 0.681579197974367] |
| all_pool | 6 | 0.0000 | 0.0000 | 3.5025 | [0.0, 0.0] |
| best_single | 1 | 0.2033 | 0.5889 | 4.1245 | [0.5011055196680212, 0.680557744572773] |
| singleton_ranking_same_k | 4 | 0.2701 | 1.1954 | 5.6531 | [1.0586880722014447, 1.330535106202725] |
| greedy_same_k | 4 | 0.4407 | 0.6832 | 2.6069 | [0.6264304381128638, 0.7431174043827352] |
| unrestricted_same_k | 4 | 0.0543 | 0.1314 | 3.1841 | [0.1025399123453275, 0.16050513722330545] |
| random_same_k_0 | 4 | 0.6122 | 0.6006 | 2.4805 | [0.5737088782553057, 0.6768030713275328] |
| random_same_k_1 | 4 | 0.0543 | 0.1314 | 3.1841 | [0.1025399123453275, 0.16050513722330545] |
| random_same_k_2 | 4 | 1.3620 | 0.8488 | 1.6248 | [1.3007456330520228, 1.4224693410901252] |
| random_same_k_3 | 4 | 1.3620 | 0.8488 | 1.6248 | [1.3007456330520228, 1.4224693410901252] |
| random_same_k_4 | 4 | 0.0543 | 0.1314 | 3.1841 | [0.1025399123453275, 0.16050513722330545] |
| validation_best_random_same_k | 4 | 0.0543 | 0.1314 | 3.1841 | [0.1025399123453275, 0.16050513722330545] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.5176118640383346, [0.4645926264061676, 0.5680444473863753]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.20325583478281797, [0.18253522533217265, 0.2237971245941769]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
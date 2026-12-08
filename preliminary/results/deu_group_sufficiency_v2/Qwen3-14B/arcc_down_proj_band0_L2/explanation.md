# Conditional group sufficiency and necessity

Motif: `arcc_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0), (1, 'up_proj', 8), (1, 'up_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.0648 | 0.0880 | 5.7790 | [0.07116508291466671, 0.10716567788632088] |
| original_graph | 4 | 0.0345 | 0.0923 | 6.4779 | [0.07431840052657414, 0.11201345807580317] |
| all_pool | 6 | 0.0000 | 0.0000 | 5.7561 | [0.0, 0.0] |
| best_single | 1 | 0.1964 | 0.3399 | 9.5399 | [0.2759900256371106, 0.40237348077126633] |
| singleton_ranking_same_k | 3 | 0.0782 | 0.9406 | 12.4546 | [0.8115166318701371, 1.0965655202531792] |
| greedy_same_k | 3 | 0.1489 | 0.2807 | 8.8308 | [0.2182468014125941, 0.3457736067407714] |
| unrestricted_same_k | 3 | 0.0648 | 0.0880 | 5.7790 | [0.07116508291466671, 0.10716567788632088] |
| random_same_k_0 | 3 | 0.7851 | 0.9037 | 1.0927 | [0.8914223402511798, 0.9122258687872236] |
| random_same_k_1 | 3 | 0.0782 | 0.9406 | 12.4546 | [0.8115166318701371, 1.0965655202531792] |
| random_same_k_2 | 3 | 1.4080 | 0.8906 | 4.8203 | [1.3273318695675376, 1.4870279918426006] |
| random_same_k_3 | 3 | 0.1359 | 0.3541 | 5.3873 | [0.31338543539552854, 0.39895456965835924] |
| random_same_k_4 | 3 | 0.0782 | 0.9406 | 12.4546 | [0.8115166318701371, 1.0965655202531792] |
| validation_best_random_same_k | 3 | 0.1359 | 0.3541 | 5.3873 | [0.31338543539552854, 0.39895456965835924] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.33988538999236684, [0.2749086252473747, 0.37865171661923636]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.11090412537118241, [0.09904679070276738, 0.125748896074526]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
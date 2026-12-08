# Conditional group sufficiency and necessity

Motif: `siqa_up_proj_band0_L3`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(2, 'up_proj', 0), (2, 'down_proj', 0), (2, 'up_proj', 27), (2, 'down_proj', 2)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1860 | 0.8875 | 4.0127 | [0.669793760574917, 1.0565885335743173] |
| original_graph | 4 | 0.1860 | 0.8875 | 4.0127 | [0.669793760574917, 1.0565885335743173] |
| all_pool | 6 | 0.0000 | 0.0000 | 3.4789 | [0.0, 0.0] |
| best_single | 1 | 0.7403 | 0.4668 | 4.6633 | [0.6591577458548776, 0.8318840501890256] |
| singleton_ranking_same_k | 4 | 0.4381 | 1.0924 | 4.2351 | [0.9132754355519174, 1.3112193197864341] |
| greedy_same_k | 4 | 0.2730 | 0.3852 | 3.5323 | [0.28203069792923524, 0.4717146699640999] |
| unrestricted_same_k | 4 | 0.2730 | 0.3852 | 3.5323 | [0.28203069792923524, 0.4717146699640999] |
| random_same_k_0 | 4 | 1.5599 | 0.6771 | 1.7451 | [1.471859812688748, 1.66524938215105] |
| random_same_k_1 | 4 | 0.1677 | 0.4106 | 3.6427 | [0.37471291506878535, 0.4488678529291735] |
| random_same_k_2 | 4 | 1.4588 | 0.6809 | 3.9303 | [1.2839106368003919, 1.6405702937590887] |
| random_same_k_3 | 4 | 1.4588 | 0.6809 | 3.9303 | [1.2839106368003919, 1.6405702937590887] |
| random_same_k_4 | 4 | 0.1677 | 0.4106 | 3.6427 | [0.37471291506878535, 0.4488678529291735] |
| validation_best_random_same_k | 4 | 0.1677 | 0.4106 | 3.6427 | [0.37471291506878535, 0.4488678529291735] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.5067167382064691, [0.3261956905461401, 0.6080341905122478]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.11634905493035351, [0.10165830186763472, 0.135501736282659]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
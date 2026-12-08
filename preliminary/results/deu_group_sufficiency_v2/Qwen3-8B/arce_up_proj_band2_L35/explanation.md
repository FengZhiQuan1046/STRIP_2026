# Conditional group sufficiency and necessity

Motif: `arce_up_proj_band2_L35`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(34, 'up_proj', 0), (34, 'down_proj', 2)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.1428 | 0.1155 | 0.8687 | [0.13353126293499742, 0.15188044614432145] |
| original_graph | 4 | 0.0132 | 0.0263 | 0.9404 | [0.022389210010530118, 0.030299976468010557] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.9200 | [0.0, 0.0] |
| best_single | 1 | 0.2294 | 0.0799 | 0.9195 | [0.21890735339718173, 0.23985245552701848] |
| singleton_ranking_same_k | 2 | 0.1202 | 0.1056 | 0.9811 | [0.11161553180563104, 0.12920186620886362] |
| greedy_same_k | 2 | 0.1428 | 0.1155 | 0.8687 | [0.13353126293499742, 0.15188044614432145] |
| unrestricted_same_k | 2 | 0.1428 | 0.1155 | 0.8687 | [0.13353126293499742, 0.15188044614432145] |
| random_same_k_0 | 2 | 0.9721 | 0.9720 | 0.0536 | [0.9667304747453496, 0.9782957771473284] |
| random_same_k_1 | 2 | 0.1428 | 0.1155 | 0.8687 | [0.13353126293499742, 0.15188044614432145] |
| random_same_k_2 | 2 | 0.9114 | 0.8623 | 0.1687 | [0.8996996218258363, 0.9227517983877416] |
| random_same_k_3 | 2 | 0.9114 | 0.8623 | 0.1687 | [0.8996996218258363, 0.9227517983877416] |
| random_same_k_4 | 2 | 0.1428 | 0.1155 | 0.8687 | [0.13353126293499742, 0.15188044614432145] |
| validation_best_random_same_k | 2 | 0.1428 | 0.1155 | 0.8687 | [0.13353126293499742, 0.15188044614432145] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.22939188701209481, [0.21890735339718173, 0.23985245552701848]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.22939188701209481, [0.21890735339718173, 0.23985245552701848]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
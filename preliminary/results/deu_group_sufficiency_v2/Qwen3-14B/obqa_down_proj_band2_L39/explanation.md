# Conditional group sufficiency and necessity

Motif: `obqa_down_proj_band2_L39`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(38, 'up_proj', 0), (38, 'down_proj', 0), (38, 'down_proj', 3)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1592 | 0.0895 | 0.7050 | [0.14942418659939768, 0.16693754998488258] |
| original_graph | 4 | 0.0956 | 0.0657 | 0.8972 | [0.0882082846049274, 0.10236343491639906] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.7548 | [0.0, 0.0] |
| best_single | 1 | 0.2815 | 0.1134 | 0.7501 | [0.2676929035062013, 0.29474587080411385] |
| singleton_ranking_same_k | 3 | 0.2169 | 0.0805 | 0.8793 | [0.20474991436224366, 0.228356813908344] |
| greedy_same_k | 3 | 0.1305 | 0.0508 | 0.8143 | [0.11866294714216802, 0.1429715683681406] |
| unrestricted_same_k | 3 | 0.1592 | 0.0895 | 0.7050 | [0.14942418659939768, 0.16693754998488258] |
| random_same_k_0 | 3 | 1.0619 | 0.9720 | 0.4246 | [1.0541137290388312, 1.0707447106633776] |
| random_same_k_1 | 3 | 0.2044 | 0.0819 | 0.9465 | [0.19472701157349206, 0.2133152279600949] |
| random_same_k_2 | 3 | 0.9688 | 0.9425 | 0.2145 | [0.9587999151641414, 0.9779500107452855] |
| random_same_k_3 | 3 | 0.2642 | 0.1187 | 0.6995 | [0.25110840602045525, 0.2768083166120119] |
| random_same_k_4 | 3 | 0.2044 | 0.0819 | 0.9465 | [0.19472701157349206, 0.2133152279600949] |
| validation_best_random_same_k | 3 | 0.2044 | 0.0819 | 0.9465 | [0.19472701157349206, 0.2133152279600949] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.24376017337624906, [0.23272663774027483, 0.2535044992344679]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.24376017337624906, [0.23272663774027483, 0.2535044992344679]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
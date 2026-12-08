# Conditional group sufficiency and necessity

Motif: `siqa_down_proj_band1_L21`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(20, 'down_proj', 0), (20, 'up_proj', 30)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.1488 | 0.1911 | 1.4349 | [0.17775621242578582, 0.20464580292949336] |
| original_graph | 4 | 0.1116 | 0.1058 | 1.5068 | [0.10085688984121809, 0.12349341323254553] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.6288 | [0.0, 0.0] |
| best_single | 1 | 0.1818 | 0.2692 | 1.5322 | [0.24683332722075407, 0.2899987155276849] |
| singleton_ranking_same_k | 2 | 0.1769 | 0.2787 | 1.4675 | [0.25312096613854645, 0.3014044407782494] |
| greedy_same_k | 2 | 0.1488 | 0.1911 | 1.4349 | [0.17775621242578582, 0.20464580292949336] |
| unrestricted_same_k | 2 | 0.1488 | 0.1911 | 1.4349 | [0.17775621242578582, 0.20464580292949336] |
| random_same_k_0 | 2 | 1.0693 | 0.9992 | 0.3792 | [1.0605498115481002, 1.0765505121091983] |
| random_same_k_1 | 2 | 0.1652 | 0.2177 | 1.6834 | [0.20028683537775124, 0.2356722142122655] |
| random_same_k_2 | 2 | 1.0727 | 0.9863 | 0.3358 | [1.0588946847174063, 1.0890246064560913] |
| random_same_k_3 | 2 | 1.0727 | 0.9863 | 0.3358 | [1.0588946847174063, 1.0890246064560913] |
| random_same_k_4 | 2 | 0.1652 | 0.2177 | 1.6834 | [0.20028683537775124, 0.2356722142122655] |
| validation_best_random_same_k | 2 | 0.1652 | 0.2177 | 1.6834 | [0.20028683537775124, 0.2356722142122655] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.26916582359352353, [0.24683332722075407, 0.2899987155276849]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.18184361619760345, [0.1656089094468684, 0.19973439312748775]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
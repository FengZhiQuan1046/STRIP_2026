# Conditional group sufficiency and necessity

Motif: `piqa_up_proj_band0_L1`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(0, 'down_proj', 0), (0, 'up_proj', 0), (0, 'up_proj', 21)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.0841 | 0.1886 | 6.6859 | [0.12720696722810235, 0.24451070952153506] |
| original_graph | 4 | 0.0870 | 0.1910 | 6.6410 | [0.1309084831781234, 0.24535552999116467] |
| all_pool | 6 | 0.0000 | 0.0000 | 6.4438 | [0.0, 0.0] |
| best_single | 1 | 0.1260 | 0.3478 | 6.6972 | [0.29376213183725575, 0.39957022449718194] |
| singleton_ranking_same_k | 3 | 0.0841 | 0.1886 | 6.6859 | [0.12720696722810235, 0.24451070952153506] |
| greedy_same_k | 3 | 0.0137 | 0.0749 | 6.5664 | [0.0632806873717222, 0.08588416272409202] |
| unrestricted_same_k | 3 | 0.0137 | 0.0749 | 6.5664 | [0.0632806873717222, 0.08588416272409202] |
| random_same_k_0 | 3 | 0.8864 | 0.9064 | 2.8711 | [0.8914227919348079, 0.9300726397098743] |
| random_same_k_1 | 3 | 0.0841 | 0.1886 | 6.6859 | [0.12720696722810235, 0.24451070952153506] |
| random_same_k_2 | 3 | 0.8812 | 0.9170 | 2.7364 | [0.9016947171636885, 0.9356783920701182] |
| random_same_k_3 | 3 | 0.1181 | 0.2017 | 6.4461 | [0.1759168637888535, 0.23102222812341092] |
| random_same_k_4 | 3 | 0.0841 | 0.1886 | 6.6859 | [0.12720696722810235, 0.24451070952153506] |
| validation_best_random_same_k | 3 | 0.0841 | 0.1886 | 6.6859 | [0.12720696722810235, 0.24451070952153506] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.20753485503292957, [0.14965336569970353, 0.2617192488738588]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.08697313484075565, [0.0746809009281204, 0.09806088358320894]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
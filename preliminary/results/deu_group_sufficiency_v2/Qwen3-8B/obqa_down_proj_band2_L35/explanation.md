# Conditional group sufficiency and necessity

Motif: `obqa_down_proj_band2_L35`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(34, 'up_proj', 0), (34, 'down_proj', 0), (34, 'up_proj', 13)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1023 | 0.0846 | 0.9919 | [0.08505337489692702, 0.12829657952698212] |
| original_graph | 4 | 0.0377 | 0.0915 | 0.9812 | [0.05217525936525396, 0.13735982177330933] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.9894 | [0.0, 0.0] |
| best_single | 1 | 0.1878 | 0.2022 | 0.9509 | [0.1486613728909871, 0.30197379105494443] |
| singleton_ranking_same_k | 3 | 0.2738 | 0.3900 | 1.0830 | [0.3117690380413423, 0.5148589042596653] |
| greedy_same_k | 3 | 0.1900 | 0.1346 | 0.9599 | [0.14316468952939465, 0.2516099930737262] |
| unrestricted_same_k | 3 | 0.1900 | 0.1346 | 0.9599 | [0.14316468952939465, 0.2516099930737262] |
| random_same_k_0 | 3 | 1.2915 | 1.2159 | 0.2114 | [1.2529310636740367, 1.3569867808509002] |
| random_same_k_1 | 3 | 0.1798 | 0.1986 | 0.9227 | [0.17680934504247678, 0.22339671679180206] |
| random_same_k_2 | 3 | 1.0976 | 1.0541 | 0.1648 | [1.0707624054985299, 1.1441854003591077] |
| random_same_k_3 | 3 | 0.2972 | 0.3584 | 1.0040 | [0.28841922019689137, 0.47054766062408826] |
| random_same_k_4 | 3 | 0.1798 | 0.1986 | 0.9227 | [0.17680934504247678, 0.22339671679180206] |
| validation_best_random_same_k | 3 | 0.1798 | 0.1986 | 0.9227 | [0.17680934504247678, 0.22339671679180206] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.20218686113454387, [0.1486613728909871, 0.2360707691616075]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.18779352726335796, [0.14559209451702385, 0.21956458090863076]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
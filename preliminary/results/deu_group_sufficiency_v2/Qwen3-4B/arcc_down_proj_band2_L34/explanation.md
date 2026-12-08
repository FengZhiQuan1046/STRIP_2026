# Conditional group sufficiency and necessity

Motif: `arcc_down_proj_band2_L34`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(33, 'up_proj', 0), (33, 'up_proj', 2), (33, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1235 | 0.1335 | 1.0224 | [0.11117918662426736, 0.1630357181217638] |
| original_graph | 4 | 0.1494 | 0.1449 | 1.1163 | [0.1133739862101852, 0.19133646281661326] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.0631 | [0.0, 0.0] |
| best_single | 1 | 0.3264 | 0.2143 | 1.0049 | [0.2708633427636835, 0.3898321454144473] |
| singleton_ranking_same_k | 3 | 0.3167 | 0.2425 | 1.1982 | [0.2492964506129085, 0.3957367913129741] |
| greedy_same_k | 3 | 0.1235 | 0.1335 | 1.0224 | [0.11117918662426736, 0.1630357181217638] |
| unrestricted_same_k | 3 | 0.1235 | 0.1335 | 1.0224 | [0.11117918662426736, 0.1630357181217638] |
| random_same_k_0 | 3 | 1.1862 | 1.2678 | 0.1868 | [1.2082176113569045, 1.3382654626946662] |
| random_same_k_1 | 3 | 0.2449 | 0.1902 | 0.9272 | [0.20759173374991402, 0.2840012238944379] |
| random_same_k_2 | 3 | 1.0045 | 1.1695 | 0.2435 | [1.1229333150846275, 1.2190593681815063] |
| random_same_k_3 | 3 | 0.2185 | 0.1650 | 1.1690 | [0.16582914497823123, 0.27822535051425706] |
| random_same_k_4 | 3 | 0.2449 | 0.1902 | 0.9272 | [0.20759173374991402, 0.2840012238944379] |
| validation_best_random_same_k | 3 | 0.2185 | 0.1650 | 1.1690 | [0.16582914497823123, 0.27822535051425706] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.22937491408986274, [0.171261629555555, 0.29462147270384004]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.22937491408986274, [0.171261629555555, 0.29462147270384004]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
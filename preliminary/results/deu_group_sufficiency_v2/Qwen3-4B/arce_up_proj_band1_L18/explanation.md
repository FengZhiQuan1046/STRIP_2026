# Conditional group sufficiency and necessity

Motif: `arce_up_proj_band1_L18`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(17, 'down_proj', 0), (17, 'up_proj', 12), (17, 'up_proj', 11)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1562 | 0.1621 | 2.7549 | [0.1513636404906866, 0.17361268876780295] |
| original_graph | 4 | 0.0366 | 0.0500 | 3.2298 | [0.04195208087033789, 0.05746485002358945] |
| all_pool | 6 | 0.0000 | 0.0000 | 3.1683 | [0.0, 0.0] |
| best_single | 1 | 0.4143 | 0.3701 | 2.5445 | [0.3931906730878553, 0.4336119190563125] |
| singleton_ranking_same_k | 3 | 0.1057 | 0.0866 | 3.2827 | [0.09642354400783315, 0.11549021070674434] |
| greedy_same_k | 3 | 0.1562 | 0.1621 | 2.7549 | [0.1513636404906866, 0.17361268876780295] |
| unrestricted_same_k | 3 | 0.1562 | 0.1621 | 2.7549 | [0.1513636404906866, 0.17361268876780295] |
| random_same_k_0 | 3 | 0.8568 | 0.8597 | 0.7808 | [0.850448588559381, 0.8715782730263699] |
| random_same_k_1 | 3 | 0.2178 | 0.2297 | 3.2092 | [0.2081805928525526, 0.25038180075098265] |
| random_same_k_2 | 3 | 0.7677 | 0.7164 | 1.0363 | [0.7503653766186194, 0.784931326436279] |
| random_same_k_3 | 3 | 0.2473 | 0.2375 | 2.6533 | [0.23434227868548024, 0.25937447529689567] |
| random_same_k_4 | 3 | 0.2178 | 0.2297 | 3.2092 | [0.2081805928525526, 0.25038180075098265] |
| validation_best_random_same_k | 3 | 0.2178 | 0.2297 | 3.2092 | [0.2081805928525526, 0.25038180075098265] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.2488533279062092, [0.23416167687465197, 0.2624693891815385]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.2488533279062092, [0.23416167687465197, 0.2624693891815385]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `arce_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0), (1, 'up_proj', 10)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.1677 | 0.1861 | 10.7186 | [0.1622972800680323, 0.2288620038452565] |
| original_graph | 4 | 0.0603 | 0.2487 | 7.7788 | [0.21017377072524626, 0.28514374953959976] |
| all_pool | 6 | 0.0000 | 0.0000 | 8.0334 | [0.0, 0.0] |
| best_single | 1 | 0.3090 | 0.2097 | 12.1351 | [0.29283077885960107, 0.3313398596303854] |
| singleton_ranking_same_k | 2 | 0.2001 | 0.4255 | 14.5851 | [0.33104130612993743, 0.5222205471247912] |
| greedy_same_k | 2 | 0.1677 | 0.1861 | 10.7186 | [0.1622972800680323, 0.2288620038452565] |
| unrestricted_same_k | 2 | 0.1677 | 0.1861 | 10.7186 | [0.1622972800680323, 0.2288620038452565] |
| random_same_k_0 | 2 | 1.2653 | 0.8945 | 4.7832 | [1.1773276978010154, 1.352462136481226] |
| random_same_k_1 | 2 | 0.2390 | 0.2946 | 13.0173 | [0.23942812942135594, 0.36808958135788594] |
| random_same_k_2 | 2 | 1.5374 | 0.8634 | 8.8959 | [1.3689890823955138, 1.6983205771414227] |
| random_same_k_3 | 2 | 1.5374 | 0.8634 | 8.8959 | [1.3689890823955138, 1.6983205771414227] |
| random_same_k_4 | 2 | 0.2390 | 0.2946 | 13.0173 | [0.23942812942135594, 0.36808958135788594] |
| validation_best_random_same_k | 2 | 0.2390 | 0.2946 | 13.0173 | [0.23942812942135594, 0.36808958135788594] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.30900956682276737, [0.29283077885960107, 0.3313398596303854]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.30900956682276737, [0.29283077885960107, 0.3313398596303854]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
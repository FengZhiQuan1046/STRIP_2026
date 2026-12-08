# Conditional group sufficiency and necessity

Motif: `hellaswag_up_proj_band2_L35`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(34, 'up_proj', 0), (34, 'up_proj', 4082), (34, 'down_proj', 0), (34, 'down_proj', 1)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.2671 | 0.2673 | 0.5830 | [0.24706555332290658, 0.29136028994003466] |
| original_graph | 4 | 0.2671 | 0.2673 | 0.5830 | [0.24706555332290658, 0.29136028994003466] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6503 | [0.0, 0.0] |
| best_single | 1 | 0.1739 | 0.2669 | 0.7080 | [0.2346961457401662, 0.2990378323526129] |
| singleton_ranking_same_k | 4 | 0.7781 | 0.6078 | 0.7976 | [0.7165199200870136, 0.8426706459927487] |
| greedy_same_k | 4 | 0.2488 | 0.2999 | 0.6792 | [0.26694089947429217, 0.33020439799064905] |
| unrestricted_same_k | 4 | 0.1242 | 0.0603 | 0.7482 | [0.094145620119299, 0.1524753779636672] |
| random_same_k_0 | 4 | 1.1219 | 0.9666 | 0.2321 | [1.0986319591921627, 1.146521483369948] |
| random_same_k_1 | 4 | 0.2593 | 0.1211 | 0.6674 | [0.2411201183754042, 0.2779873500600181] |
| random_same_k_2 | 4 | 1.1936 | 1.1292 | 0.1926 | [1.1535809865548297, 1.23559706924389] |
| random_same_k_3 | 4 | 1.1936 | 1.1292 | 0.1926 | [1.1535809865548297, 1.23559706924389] |
| random_same_k_4 | 4 | 0.2593 | 0.1211 | 0.6674 | [0.2411201183754042, 0.2779873500600181] |
| validation_best_random_same_k | 4 | 0.2593 | 0.1211 | 0.6674 | [0.2411201183754042, 0.2779873500600181] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.17957995781909195, [0.15395132743654769, 0.20267989258853572]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.06453182401271408, [0.05566940060120307, 0.07217840809105565]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `hellaswag_up_proj_band0_L3`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(2, 'up_proj', 197), (2, 'up_proj', 2), (2, 'up_proj', 5), (2, 'up_proj', 15)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 1.1426 | 0.9305 | 2.1050 | [1.0391626175930457, 1.2432318744937136] |
| original_graph | 4 | 1.1426 | 0.9305 | 2.1050 | [1.0391626175930457, 1.2432318744937136] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.2288 | [0.0, 0.0] |
| best_single | 1 | 0.7016 | 0.5331 | 0.6094 | [0.6495222504312432, 0.760955413940654] |
| singleton_ranking_same_k | 4 | 2.2532 | 1.1628 | 1.9779 | [2.040024973746726, 2.4802325861346457] |
| greedy_same_k | 4 | 1.1751 | 0.7141 | 0.7540 | [1.1169038259781912, 1.2431192761687049] |
| unrestricted_same_k | 4 | 0.2628 | 0.3849 | 2.4150 | [0.3090750079139141, 0.4741389546632579] |
| random_same_k_0 | 4 | 1.1067 | 0.8126 | 0.8859 | [0.9794426541977358, 1.2753364357680306] |
| random_same_k_1 | 4 | 0.2628 | 0.3849 | 2.4150 | [0.3090750079139141, 0.4741389546632579] |
| random_same_k_2 | 4 | 1.5037 | 1.1712 | 2.0974 | [1.3905241490119464, 1.619184549165261] |
| random_same_k_3 | 4 | 1.5037 | 1.1712 | 2.0974 | [1.3905241490119464, 1.619184549165261] |
| random_same_k_4 | 4 | 0.2628 | 0.3849 | 2.4150 | [0.3090750079139141, 0.4741389546632579] |
| validation_best_random_same_k | 4 | 0.2628 | 0.3849 | 2.4150 | [0.3090750079139141, 0.4741389546632579] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.39031979770549563, [0.31620184890565944, 0.4787170486702453]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.2647915254408969, [0.1855209933816232, 0.36119328781735127]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
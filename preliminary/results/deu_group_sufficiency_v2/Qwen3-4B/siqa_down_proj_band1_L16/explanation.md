# Conditional group sufficiency and necessity

Motif: `siqa_down_proj_band1_L16`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(15, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 1 | 0.2288 | 0.2615 | 0.4782 | [0.20752262831636295, 0.307743939039165] |
| original_graph | 4 | 0.1225 | 0.1697 | 0.3904 | [0.13523370398383863, 0.2100368096907624] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.3332 | [0.0, 0.0] |
| best_single | 1 | 0.2288 | 0.2615 | 0.4782 | [0.20752262831636295, 0.307743939039165] |
| singleton_ranking_same_k | 1 | 0.2288 | 0.2615 | 0.4782 | [0.20752262831636295, 0.307743939039165] |
| greedy_same_k | 1 | 0.2288 | 0.2615 | 0.4782 | [0.20752262831636295, 0.307743939039165] |
| unrestricted_same_k | 1 | 0.2288 | 0.2615 | 0.4782 | [0.20752262831636295, 0.307743939039165] |
| random_same_k_0 | 1 | 1.1114 | 1.0588 | 0.3647 | [1.0758679048350188, 1.1474312544406389] |
| random_same_k_1 | 1 | 0.2288 | 0.2615 | 0.4782 | [0.20752262831636295, 0.307743939039165] |
| random_same_k_2 | 1 | 0.6540 | 0.7315 | 0.1670 | [0.7055577981515386, 0.7532592531335471] |
| random_same_k_3 | 1 | 0.6540 | 0.7315 | 0.1670 | [0.7055577981515386, 0.7532592531335471] |
| random_same_k_4 | 1 | 0.2288 | 0.2615 | 0.4782 | [0.20752262831636295, 0.307743939039165] |
| validation_best_random_same_k | 1 | 0.2288 | 0.2615 | 0.4782 | [0.20752262831636295, 0.307743939039165] |

## Minimality audit

Proper nonempty subsets checked: 0
Smallest proper-subset joint error, with interval: None, None
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: None, None
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
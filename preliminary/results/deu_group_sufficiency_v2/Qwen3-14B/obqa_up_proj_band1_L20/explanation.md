# Conditional group sufficiency and necessity

Motif: `obqa_up_proj_band1_L20`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(19, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 1 | 0.1718 | 0.1757 | 0.5603 | [0.15000407459429047, 0.2089631547562846] |
| original_graph | 4 | 0.1743 | 0.1850 | 0.5849 | [0.1638670055889211, 0.2073659768851493] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6120 | [0.0, 0.0] |
| best_single | 1 | 0.1718 | 0.1757 | 0.5603 | [0.15000407459429047, 0.2089631547562846] |
| singleton_ranking_same_k | 1 | 0.1718 | 0.1757 | 0.5603 | [0.15000407459429047, 0.2089631547562846] |
| greedy_same_k | 1 | 0.1718 | 0.1757 | 0.5603 | [0.15000407459429047, 0.2089631547562846] |
| unrestricted_same_k | 1 | 0.1718 | 0.1757 | 0.5603 | [0.15000407459429047, 0.2089631547562846] |
| random_same_k_0 | 1 | 0.9941 | 0.9953 | 0.0393 | [0.992124204680956, 0.9995874963869495] |
| random_same_k_1 | 1 | 0.1718 | 0.1757 | 0.5603 | [0.15000407459429047, 0.2089631547562846] |
| random_same_k_2 | 1 | 1.0326 | 1.0183 | 0.1623 | [1.019973678471725, 1.045734873038924] |
| random_same_k_3 | 1 | 1.0326 | 1.0183 | 0.1623 | [1.019973678471725, 1.045734873038924] |
| random_same_k_4 | 1 | 0.1718 | 0.1757 | 0.5603 | [0.15000407459429047, 0.2089631547562846] |
| validation_best_random_same_k | 1 | 0.1718 | 0.1757 | 0.5603 | [0.15000407459429047, 0.2089631547562846] |

## Minimality audit

Proper nonempty subsets checked: 0
Smallest proper-subset joint error, with interval: None, None
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: None, None
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
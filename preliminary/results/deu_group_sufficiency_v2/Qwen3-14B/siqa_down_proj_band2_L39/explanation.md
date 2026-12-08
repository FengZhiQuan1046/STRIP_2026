# Conditional group sufficiency and necessity

Motif: `siqa_down_proj_band2_L39`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(38, 'up_proj', 0), (38, 'down_proj', 0), (38, 'down_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.2046 | 0.0607 | 0.6450 | [0.1884287663893318, 0.2204292741810919] |
| original_graph | 4 | 0.0220 | 0.0171 | 0.6564 | [0.01857550233918902, 0.02496117577284691] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6529 | [0.0, 0.0] |
| best_single | 1 | 0.3974 | 0.1988 | 0.8904 | [0.3646527666544876, 0.43001278192124787] |
| singleton_ranking_same_k | 3 | 0.3638 | 0.2129 | 0.9377 | [0.32619452883736355, 0.408684566917624] |
| greedy_same_k | 3 | 0.2046 | 0.0607 | 0.6450 | [0.1884287663893318, 0.2204292741810919] |
| unrestricted_same_k | 3 | 0.2046 | 0.0607 | 0.6450 | [0.1884287663893318, 0.2204292741810919] |
| random_same_k_0 | 3 | 1.0278 | 1.1936 | 0.3401 | [1.132549510566143, 1.2401890606506591] |
| random_same_k_1 | 3 | 0.2046 | 0.0607 | 0.6450 | [0.1884287663893318, 0.2204292741810919] |
| random_same_k_2 | 3 | 1.0142 | 1.0765 | 0.2542 | [1.0277558155258932, 1.1174738864765619] |
| random_same_k_3 | 3 | 0.3612 | 0.1918 | 0.9315 | [0.32420606680260083, 0.40421730068878337] |
| random_same_k_4 | 3 | 0.2046 | 0.0607 | 0.6450 | [0.1884287663893318, 0.2204292741810919] |
| validation_best_random_same_k | 3 | 0.2046 | 0.0607 | 0.6450 | [0.1884287663893318, 0.2204292741810919] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.3550768844194894, [0.3260800902631985, 0.38175579222422995]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.3550768844194894, [0.3260800902631985, 0.38175579222422995]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
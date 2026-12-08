# Conditional group sufficiency and necessity

Motif: `piqa_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0), (1, 'up_proj', 1), (1, 'up_proj', 8)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.0506 | 0.1671 | 5.4368 | [0.13013170043181027, 0.21301378411390576] |
| original_graph | 4 | 0.0115 | 0.0474 | 5.7135 | [0.03968251124081366, 0.06137527151975401] |
| all_pool | 6 | 0.0000 | 0.0000 | 5.5866 | [0.0, 0.0] |
| best_single | 1 | 0.1926 | 0.2442 | 8.2969 | [0.19506055668878075, 0.32893761195084] |
| singleton_ranking_same_k | 3 | 0.0592 | 0.6478 | 10.4158 | [0.45726851332679525, 0.9190156871474087] |
| greedy_same_k | 3 | 0.1917 | 0.2320 | 8.1615 | [0.19090221938058372, 0.31525799070457566] |
| unrestricted_same_k | 3 | 0.0506 | 0.1671 | 5.4368 | [0.13013170043181027, 0.21301378411390576] |
| random_same_k_0 | 3 | 1.5869 | 0.9492 | 5.5681 | [1.4092983351623878, 1.8793199035639234] |
| random_same_k_1 | 3 | 0.0506 | 0.1671 | 5.4368 | [0.13013170043181027, 0.21301378411390576] |
| random_same_k_2 | 3 | 1.4145 | 0.8915 | 4.7153 | [1.3207084226422838, 1.567501521448045] |
| random_same_k_3 | 3 | 0.1163 | 0.4071 | 8.8217 | [0.281870244538757, 0.5850427218412803] |
| random_same_k_4 | 3 | 0.0506 | 0.1671 | 5.4368 | [0.13013170043181027, 0.21301378411390576] |
| validation_best_random_same_k | 3 | 0.0506 | 0.1671 | 5.4368 | [0.13013170043181027, 0.21301378411390576] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.24424948943366045, [0.19506055668878075, 0.32467290358322826]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.11381102970765936, [0.09979294832007668, 0.11978958941942165]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
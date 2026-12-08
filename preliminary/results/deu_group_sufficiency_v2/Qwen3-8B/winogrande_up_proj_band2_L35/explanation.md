# Conditional group sufficiency and necessity

Motif: `winogrande_up_proj_band2_L35`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(34, 'up_proj', 0), (34, 'down_proj', 0), (34, 'up_proj', 13)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.0668 | 0.0443 | 0.5216 | [0.055688893694173694, 0.07756042527058674] |
| original_graph | 4 | 0.0149 | 0.0219 | 0.5351 | [0.017351192715403765, 0.02636675607682267] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.5300 | [0.0, 0.0] |
| best_single | 1 | 0.1503 | 0.2556 | 0.4264 | [0.2045196601229877, 0.31529068122148435] |
| singleton_ranking_same_k | 3 | 0.2688 | 0.5098 | 0.4998 | [0.4449308979681066, 0.58823690403084] |
| greedy_same_k | 3 | 0.1380 | 0.2443 | 0.4712 | [0.1932547351924544, 0.30638651786051296] |
| unrestricted_same_k | 3 | 0.0668 | 0.0443 | 0.5216 | [0.055688893694173694, 0.07756042527058674] |
| random_same_k_0 | 3 | 1.0061 | 0.9814 | 0.1543 | [1.000640901263574, 1.011256277500563] |
| random_same_k_1 | 3 | 0.2403 | 0.5149 | 0.5369 | [0.44748916183835763, 0.595944041613594] |
| random_same_k_2 | 3 | 1.4795 | 1.2047 | 0.2265 | [1.4200782768432594, 1.5534483460677992] |
| random_same_k_3 | 3 | 0.2542 | 0.2778 | 0.4232 | [0.25423080994082564, 0.30488882202956474] |
| random_same_k_4 | 3 | 0.2403 | 0.5149 | 0.5369 | [0.44748916183835763, 0.595944041613594] |
| validation_best_random_same_k | 3 | 0.2542 | 0.2778 | 0.4232 | [0.25423080994082564, 0.30488882202956474] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.2555533267702112, [0.2045196601229877, 0.29803933382914766]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.1502829721670358, [0.12206306013322317, 0.18282151935114455]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
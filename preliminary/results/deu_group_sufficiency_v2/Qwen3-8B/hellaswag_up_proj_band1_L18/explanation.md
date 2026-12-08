# Conditional group sufficiency and necessity

Motif: `hellaswag_up_proj_band1_L18`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(17, 'up_proj', 8), (17, 'up_proj', 5), (17, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1141 | 0.1215 | 0.7481 | [0.1016585064531429, 0.14179767642932825] |
| original_graph | 4 | 0.0734 | 0.0881 | 0.7177 | [0.07068166216391095, 0.10280012338077786] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6905 | [0.0, 0.0] |
| best_single | 1 | 0.6937 | 0.7134 | 0.3638 | [0.6681537348408302, 0.760152600450209] |
| singleton_ranking_same_k | 3 | 0.1141 | 0.1215 | 0.7481 | [0.1016585064531429, 0.14179767642932825] |
| greedy_same_k | 3 | 0.1141 | 0.1215 | 0.7481 | [0.1016585064531429, 0.14179767642932825] |
| unrestricted_same_k | 3 | 0.1141 | 0.1215 | 0.7481 | [0.1016585064531429, 0.14179767642932825] |
| random_same_k_0 | 3 | 0.7041 | 0.6964 | 0.3876 | [0.6806078027202755, 0.7356289684003862] |
| random_same_k_1 | 3 | 0.5871 | 0.5775 | 0.4873 | [0.5254753191944751, 0.6429128265415336] |
| random_same_k_2 | 3 | 0.4781 | 0.4675 | 0.6411 | [0.43580759009389747, 0.5225917026503182] |
| random_same_k_3 | 3 | 0.4596 | 0.4460 | 0.6326 | [0.4183507803875224, 0.5001361583310054] |
| random_same_k_4 | 3 | 0.5871 | 0.5775 | 0.4873 | [0.5254753191944751, 0.6429128265415336] |
| validation_best_random_same_k | 3 | 0.4596 | 0.4460 | 0.6326 | [0.4183507803875224, 0.5001361583310054] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.42855906924912235, [0.38971741139621247, 0.46113292129450767]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.42855906924912235, [0.38971741139621247, 0.46091558859632514]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
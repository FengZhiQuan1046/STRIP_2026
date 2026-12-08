# Conditional group sufficiency and necessity

Motif: `hellaswag_up_proj_band1_L17`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(16, 'down_proj', 0), (16, 'up_proj', 9), (16, 'up_proj', 17), (16, 'up_proj', 23)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.2171 | 0.1954 | 0.5557 | [0.14360541506709376, 0.31387030825381546] |
| original_graph | 4 | 0.2171 | 0.1954 | 0.5557 | [0.14360541506709376, 0.31387030825381546] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.5702 | [0.0, 0.0] |
| best_single | 1 | 0.6791 | 0.7600 | 0.2214 | [0.5675843963308208, 1.0149642938916377] |
| singleton_ranking_same_k | 4 | 0.6657 | 0.8458 | 0.4302 | [0.6096722287331102, 1.1775262666426072] |
| greedy_same_k | 4 | 0.5106 | 0.4877 | 0.4158 | [0.41987580816867626, 0.6679491588271841] |
| unrestricted_same_k | 4 | 0.2171 | 0.1954 | 0.5557 | [0.14360541506709376, 0.31387030825381546] |
| random_same_k_0 | 4 | 0.8291 | 0.7711 | 0.3382 | [0.7374113697276302, 0.9275951333825594] |
| random_same_k_1 | 4 | 0.4315 | 0.4830 | 0.5631 | [0.35405975966598296, 0.6442153527290128] |
| random_same_k_2 | 4 | 0.5161 | 0.6016 | 0.4843 | [0.4298269768540916, 0.8394185973232302] |
| random_same_k_3 | 4 | 0.5161 | 0.6016 | 0.4843 | [0.4298269768540916, 0.8394185973232302] |
| random_same_k_4 | 4 | 0.4315 | 0.4830 | 0.5631 | [0.35405975966598296, 0.6442153527290128] |
| validation_best_random_same_k | 4 | 0.4315 | 0.4830 | 0.5631 | [0.35405975966598296, 0.6442153527290128] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.541310549073881, [0.40378093714274166, 0.6712432930087102]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.5075328783298299, [0.3632045202397156, 0.6314682953567876]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
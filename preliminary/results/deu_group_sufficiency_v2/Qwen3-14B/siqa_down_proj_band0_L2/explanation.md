# Conditional group sufficiency and necessity

Motif: `siqa_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0), (1, 'up_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.1211 | 0.1463 | 6.2374 | [0.12816758770290831, 0.1690458525778782] |
| original_graph | 4 | 0.0398 | 0.0757 | 6.4654 | [0.05679185020409912, 0.09322689521687744] |
| all_pool | 6 | 0.0000 | 0.0000 | 6.0656 | [0.0, 0.0] |
| best_single | 1 | 0.8983 | 0.9494 | 0.9355 | [0.944776863055008, 0.9532873296432299] |
| singleton_ranking_same_k | 2 | 0.6782 | 0.9153 | 2.1122 | [0.9088662525452128, 0.921449049438384] |
| greedy_same_k | 2 | 0.6782 | 0.9153 | 2.1122 | [0.9088662525452128, 0.921449049438384] |
| unrestricted_same_k | 2 | 0.1211 | 0.1463 | 6.2374 | [0.12816758770290831, 0.1690458525778782] |
| random_same_k_0 | 2 | 0.8533 | 0.9870 | 1.9153 | [0.9838747318880315, 0.9906752383267242] |
| random_same_k_1 | 2 | 0.1523 | 0.6378 | 13.7155 | [0.5545585049076662, 0.7386589734790857] |
| random_same_k_2 | 2 | 1.7001 | 0.8739 | 8.9183 | [1.606278336230397, 1.8203262134891962] |
| random_same_k_3 | 2 | 1.7001 | 0.8739 | 8.9183 | [1.606278336230397, 1.8203262134891962] |
| random_same_k_4 | 2 | 0.1523 | 0.6378 | 13.7155 | [0.5545585049076662, 0.7386589734790857] |
| validation_best_random_same_k | 2 | 0.1523 | 0.6378 | 13.7155 | [0.5545585049076662, 0.7386589734790857] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.9050749997635775, [0.7847618672222197, 1.0507158122837903]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.21723487743720868, [0.2070412672785993, 0.22888315221297933]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `arce_down_proj_band2_L39`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(38, 'up_proj', 0), (38, 'down_proj', 0), (38, 'down_proj', 1), (38, 'up_proj', 2)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0565 | 0.0287 | 0.6438 | [0.04672564870406877, 0.066212550905855] |
| original_graph | 4 | 0.0565 | 0.0287 | 0.6438 | [0.04672564870406877, 0.066212550905855] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6414 | [0.0, 0.0] |
| best_single | 1 | 1.0009 | 0.9961 | 0.0146 | [0.9952213448683418, 1.010753813222692] |
| singleton_ranking_same_k | 4 | 1.0811 | 1.5723 | 0.5119 | [1.3377544540181725, 1.8041410596016767] |
| greedy_same_k | 4 | 1.2738 | 1.0834 | 0.6578 | [1.0992400627644103, 1.4643739311499808] |
| unrestricted_same_k | 4 | 0.0565 | 0.0287 | 0.6438 | [0.04672564870406877, 0.066212550905855] |
| random_same_k_0 | 4 | 1.3906 | 1.5180 | 0.4109 | [1.2955251305933422, 1.7386484842589485] |
| random_same_k_1 | 4 | 0.6374 | 0.7632 | 0.6359 | [0.5953237728964352, 0.9320579407828865] |
| random_same_k_2 | 4 | 1.3278 | 1.8738 | 0.5737 | [1.6073076370032149, 2.1361446404587934] |
| random_same_k_3 | 4 | 1.3278 | 1.8738 | 0.5737 | [1.6073076370032149, 2.1361446404587934] |
| random_same_k_4 | 4 | 0.6374 | 0.7632 | 0.6359 | [0.5953237728964352, 0.9320579407828865] |
| validation_best_random_same_k | 4 | 0.6374 | 0.7632 | 0.6359 | [0.5953237728964352, 0.9320579407828865] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.6133807646547138, [0.5443227863424234, 0.6881260683406216]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.6133807646547138, [0.5375626758327895, 0.6876463482314806]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
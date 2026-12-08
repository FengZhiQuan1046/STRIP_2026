# Conditional group sufficiency and necessity

Motif: `piqa_up_proj_band1_L13`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(12, 'down_proj', 3), (12, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.1395 | 0.1827 | 0.2736 | [0.14073320386728236, 0.22241498932010928] |
| original_graph | 4 | 0.1701 | 0.1623 | 0.3368 | [0.11793661206839319, 0.2232355845612086] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.3501 | [0.0, 0.0] |
| best_single | 1 | 0.4896 | 0.5353 | 0.3750 | [0.47125097730554366, 0.5944333554199517] |
| singleton_ranking_same_k | 2 | 0.1395 | 0.1827 | 0.2736 | [0.14073320386728236, 0.22241498932010928] |
| greedy_same_k | 2 | 0.1395 | 0.1827 | 0.2736 | [0.14073320386728236, 0.22241498932010928] |
| unrestricted_same_k | 2 | 0.1395 | 0.1827 | 0.2736 | [0.14073320386728236, 0.22241498932010928] |
| random_same_k_0 | 2 | 0.8314 | 0.8659 | 0.1343 | [0.8244827340816507, 0.9088514864565428] |
| random_same_k_1 | 2 | 0.1395 | 0.1827 | 0.2736 | [0.14073320386728236, 0.22241498932010928] |
| random_same_k_2 | 2 | 0.9007 | 0.9845 | 0.2103 | [0.947940792359999, 1.016349066356352] |
| random_same_k_3 | 2 | 0.9007 | 0.9845 | 0.2103 | [0.947940792359999, 1.016349066356352] |
| random_same_k_4 | 2 | 0.1395 | 0.1827 | 0.2736 | [0.14073320386728236, 0.22241498932010928] |
| validation_best_random_same_k | 2 | 0.1395 | 0.1827 | 0.2736 | [0.14073320386728236, 0.22241498932010928] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.5352930812868727, [0.47125097730554366, 0.5944333554199517]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.48957381952525936, [0.4366830609496823, 0.5422860341261395]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
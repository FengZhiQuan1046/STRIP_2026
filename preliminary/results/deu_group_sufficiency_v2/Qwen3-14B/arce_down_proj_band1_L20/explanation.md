# Conditional group sufficiency and necessity

Motif: `arce_down_proj_band1_L20`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(19, 'down_proj', 0), (19, 'down_proj', 3), (19, 'up_proj', 17), (19, 'up_proj', 18)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.4407 | 0.6052 | 0.8205 | [0.5187532535550085, 0.7101591069432583] |
| original_graph | 4 | 0.4407 | 0.6052 | 0.8205 | [0.5187532535550085, 0.7101591069432583] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.7233 | [0.0, 0.0] |
| best_single | 1 | 0.7985 | 0.7211 | 0.3256 | [0.7619759173386415, 0.8421420696069956] |
| singleton_ranking_same_k | 4 | 1.0530 | 1.3753 | 1.0673 | [1.1827004254937998, 1.5889792072675268] |
| greedy_same_k | 4 | 1.0530 | 1.3753 | 1.0673 | [1.1827004254937998, 1.5889792072675268] |
| unrestricted_same_k | 4 | 0.1905 | 0.2287 | 0.7075 | [0.1949719321645481, 0.26584767729741166] |
| random_same_k_0 | 4 | 2.3560 | 1.9321 | 0.5889 | [2.1479351019126756, 2.6056058311752635] |
| random_same_k_1 | 4 | 0.1905 | 0.2287 | 0.7075 | [0.1949719321645481, 0.26584767729741166] |
| random_same_k_2 | 4 | 2.1608 | 1.8812 | 0.4457 | [1.959276369906483, 2.4070046066253643] |
| random_same_k_3 | 4 | 2.1608 | 1.8812 | 0.4457 | [1.959276369906483, 2.4070046066253643] |
| random_same_k_4 | 4 | 0.1905 | 0.2287 | 0.7075 | [0.1949719321645481, 0.26584767729741166] |
| validation_best_random_same_k | 4 | 0.1905 | 0.2287 | 0.7075 | [0.1949719321645481, 0.26584767729741166] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.764363300208912, [0.6621748692164824, 0.832738510978059]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.5729407153339484, [0.4952054215134029, 0.6621914122962614]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
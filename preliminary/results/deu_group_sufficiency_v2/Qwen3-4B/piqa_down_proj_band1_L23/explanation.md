# Conditional group sufficiency and necessity

Motif: `piqa_down_proj_band1_L23`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(22, 'up_proj', 0), (22, 'down_proj', 0), (22, 'up_proj', 19), (22, 'up_proj', 15)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.2371 | 0.3044 | 0.4150 | [0.2649486848065789, 0.361200213447676] |
| original_graph | 4 | 0.2371 | 0.3044 | 0.4150 | [0.2649486848065789, 0.361200213447676] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.4540 | [0.0, 0.0] |
| best_single | 1 | 0.9693 | 0.9916 | 0.0517 | [0.9040292265135812, 1.099760055017027] |
| singleton_ranking_same_k | 4 | 0.7849 | 0.7627 | 0.3583 | [0.6574942412593571, 0.9937468202433256] |
| greedy_same_k | 4 | 0.5644 | 0.5109 | 0.4164 | [0.41508709116322484, 0.7504133355888705] |
| unrestricted_same_k | 4 | 0.2371 | 0.3044 | 0.4150 | [0.2649486848065789, 0.361200213447676] |
| random_same_k_0 | 4 | 0.8841 | 0.8960 | 0.1824 | [0.7135628210535458, 1.127271995301339] |
| random_same_k_1 | 4 | 0.5174 | 0.7304 | 0.4397 | [0.4914675729797516, 1.0000057691425746] |
| random_same_k_2 | 4 | 1.0570 | 1.1784 | 0.2338 | [0.8537222033892846, 1.6031335007672667] |
| random_same_k_3 | 4 | 1.0570 | 1.1784 | 0.2338 | [0.8537222033892846, 1.6031335007672667] |
| random_same_k_4 | 4 | 0.5174 | 0.7304 | 0.4397 | [0.4914675729797516, 1.0000057691425746] |
| validation_best_random_same_k | 4 | 0.5174 | 0.7304 | 0.4397 | [0.4914675729797516, 1.0000057691425746] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.6831387398053027, [0.46530050269065537, 0.7789797196796847]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.5172414530595676, [0.41381371265030414, 0.6207688824395586]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
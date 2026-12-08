# Conditional group sufficiency and necessity

Motif: `arcc_up_proj_band1_L19`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(18, 'down_proj', 162), (18, 'up_proj', 1), (18, 'down_proj', 0), (18, 'up_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1181 | 0.1348 | 0.4128 | [0.10644759981842795, 0.15730677792426237] |
| original_graph | 4 | 0.1181 | 0.1348 | 0.4128 | [0.10644759981842795, 0.15730677792426237] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.4441 | [0.0, 0.0] |
| best_single | 1 | 0.3998 | 0.3759 | 0.5469 | [0.34627560066978796, 0.4582096371576914] |
| singleton_ranking_same_k | 4 | 0.3978 | 0.3972 | 0.3689 | [0.35928375125791856, 0.45581103531609546] |
| greedy_same_k | 4 | 0.2525 | 0.2063 | 0.5679 | [0.20277346935402035, 0.3051801273076192] |
| unrestricted_same_k | 4 | 0.1181 | 0.1348 | 0.4128 | [0.10644759981842795, 0.15730677792426237] |
| random_same_k_0 | 4 | 1.0335 | 1.1248 | 0.6619 | [1.0861379982136967, 1.1618406912205363] |
| random_same_k_1 | 4 | 0.3978 | 0.3972 | 0.3689 | [0.35928375125791856, 0.45581103531609546] |
| random_same_k_2 | 4 | 0.2587 | 0.2513 | 0.3690 | [0.22383543143208423, 0.2969919968286335] |
| random_same_k_3 | 4 | 0.2587 | 0.2513 | 0.3690 | [0.22383543143208423, 0.2969919968286335] |
| random_same_k_4 | 4 | 0.3978 | 0.3972 | 0.3689 | [0.35928375125791856, 0.45581103531609546] |
| validation_best_random_same_k | 4 | 0.2587 | 0.2513 | 0.3690 | [0.22383543143208423, 0.2969919968286335] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.25611665910983306, [0.22148067859690596, 0.2915424618541686]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.25611665910983306, [0.21971603074714763, 0.2915424618541686]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
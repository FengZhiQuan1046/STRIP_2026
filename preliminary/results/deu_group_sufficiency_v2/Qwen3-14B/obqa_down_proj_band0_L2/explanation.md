# Conditional group sufficiency and necessity

Motif: `obqa_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 1 | 0.0986 | 0.1070 | 9.8577 | [0.0941069627681959, 0.1331566597801942] |
| original_graph | 4 | 0.0041 | 0.0456 | 9.9344 | [0.0353847060195011, 0.05676452929197477] |
| all_pool | 6 | 0.0000 | 0.0000 | 9.2079 | [0.0, 0.0] |
| best_single | 1 | 0.0986 | 0.1070 | 9.8577 | [0.0941069627681959, 0.1331566597801942] |
| singleton_ranking_same_k | 1 | 0.0986 | 0.1070 | 9.8577 | [0.0941069627681959, 0.1331566597801942] |
| greedy_same_k | 1 | 0.0986 | 0.1070 | 9.8577 | [0.0941069627681959, 0.1331566597801942] |
| unrestricted_same_k | 1 | 0.0986 | 0.1070 | 9.8577 | [0.0941069627681959, 0.1331566597801942] |
| random_same_k_0 | 1 | 1.0342 | 1.0039 | 1.0487 | [1.0222020253628168, 1.0483987284309428] |
| random_same_k_1 | 1 | 0.0986 | 0.1070 | 9.8577 | [0.0941069627681959, 0.1331566597801942] |
| random_same_k_2 | 1 | 1.0537 | 0.9661 | 1.5557 | [1.0377167602208077, 1.0706796401023264] |
| random_same_k_3 | 1 | 1.0537 | 0.9661 | 1.5557 | [1.0377167602208077, 1.0706796401023264] |
| random_same_k_4 | 1 | 0.0986 | 0.1070 | 9.8577 | [0.0941069627681959, 0.1331566597801942] |
| validation_best_random_same_k | 1 | 0.0986 | 0.1070 | 9.8577 | [0.0941069627681959, 0.1331566597801942] |

## Minimality audit

Proper nonempty subsets checked: 0
Smallest proper-subset joint error, with interval: None, None
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: None, None
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
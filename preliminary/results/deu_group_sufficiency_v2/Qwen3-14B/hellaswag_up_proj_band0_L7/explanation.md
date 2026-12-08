# Conditional group sufficiency and necessity

Motif: `hellaswag_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 5), (6, 'down_proj', 0), (6, 'down_proj', 4), (6, 'down_proj', 1)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.4580 | 0.7134 | 5.6370 | [0.6312539008605735, 0.8068317141126469] |
| original_graph | 4 | 0.4580 | 0.7134 | 5.6370 | [0.6312539008605735, 0.8068317141126469] |
| all_pool | 6 | 0.0000 | 0.0000 | 4.6086 | [0.0, 0.0] |
| best_single | 1 | 0.7023 | 0.9044 | 1.8557 | [0.8629937258201716, 0.9403121793011856] |
| singleton_ranking_same_k | 4 | 0.6529 | 1.3452 | 5.4644 | [1.2561935817899545, 1.4675640679190574] |
| greedy_same_k | 4 | 0.4495 | 0.4749 | 6.9914 | [0.4158007131004281, 0.5815924579860132] |
| unrestricted_same_k | 4 | 0.4495 | 0.4749 | 6.9914 | [0.4158007131004281, 0.5815924579860132] |
| random_same_k_0 | 4 | 0.7619 | 0.7907 | 6.9929 | [0.6941287137086998, 0.9216256806127029] |
| random_same_k_1 | 4 | 0.4940 | 1.2072 | 4.7028 | [1.1288694476215129, 1.310317599972986] |
| random_same_k_2 | 4 | 0.6284 | 0.8430 | 5.4530 | [0.760014971193496, 0.948722401838884] |
| random_same_k_3 | 4 | 0.6284 | 0.8430 | 5.4530 | [0.760014971193496, 0.948722401838884] |
| random_same_k_4 | 4 | 0.4940 | 1.2072 | 4.7028 | [1.1288694476215129, 1.310317599972986] |
| validation_best_random_same_k | 4 | 0.7619 | 0.7907 | 6.9929 | [0.6941287137086998, 0.9216256806127029] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.49222721785995194, [0.40239383800850537, 0.611722884547791]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.42941663750713055, [0.34948481167401024, 0.5414573285908385]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
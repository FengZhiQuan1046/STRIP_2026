# Conditional group sufficiency and necessity

Motif: `winogrande_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 10), (6, 'down_proj', 34), (6, 'down_proj', 13), (6, 'down_proj', 5)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3944 | 0.1584 | 1.9185 | [0.3549640451618134, 0.45208491082033925] |
| original_graph | 4 | 0.3944 | 0.1584 | 1.9185 | [0.3549640451618134, 0.45208491082033925] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.9268 | [0.0, 0.0] |
| best_single | 1 | 0.6913 | 0.2970 | 1.3644 | [0.6318809832425828, 0.7495133213875027] |
| singleton_ranking_same_k | 4 | 1.1964 | 0.5269 | 1.5171 | [1.0402419171299597, 1.4013435913347223] |
| greedy_same_k | 4 | 0.9064 | 0.5566 | 1.3862 | [0.7860130841676523, 1.0671757900031242] |
| unrestricted_same_k | 4 | 0.3944 | 0.1584 | 1.9185 | [0.3549640451618134, 0.45208491082033925] |
| random_same_k_0 | 4 | 0.8004 | 0.5970 | 1.3876 | [0.760045054299705, 0.8477721542059373] |
| random_same_k_1 | 4 | 1.1232 | 0.8684 | 2.1500 | [1.0375486008758652, 1.2436159608989403] |
| random_same_k_2 | 4 | 0.9636 | 0.4380 | 1.4055 | [0.8387130042846681, 1.126582833348812] |
| random_same_k_3 | 4 | 0.9636 | 0.4380 | 1.4055 | [0.8387130042846681, 1.126582833348812] |
| random_same_k_4 | 4 | 1.1232 | 0.8684 | 2.1500 | [1.0375486008758652, 1.2436159608989403] |
| validation_best_random_same_k | 4 | 0.8004 | 0.5970 | 1.3876 | [0.760045054299705, 0.8477721542059373] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.6913310631925035, [0.6318809832425828, 0.7495133213875027]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.6913310631925035, [0.6318809832425828, 0.7495133213875027]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
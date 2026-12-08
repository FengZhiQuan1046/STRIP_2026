# Conditional group sufficiency and necessity

Motif: `siqa_up_proj_band1_L21`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(20, 'down_proj', 0), (20, 'down_proj', 10), (20, 'up_proj', 15), (20, 'up_proj', 30)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1219 | 0.1646 | 1.7398 | [0.14895924023950877, 0.17937578282812347] |
| original_graph | 4 | 0.1219 | 0.1646 | 1.7398 | [0.14895924023950877, 0.17937578282812347] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.6584 | [0.0, 0.0] |
| best_single | 1 | 0.2587 | 0.4383 | 1.5322 | [0.39552050456919374, 0.4783387831633572] |
| singleton_ranking_same_k | 4 | 0.1265 | 0.2305 | 1.6218 | [0.21231239366583854, 0.24810047160331242] |
| greedy_same_k | 4 | 0.0864 | 0.1246 | 1.6148 | [0.11160316291872294, 0.13801199483103663] |
| unrestricted_same_k | 4 | 0.1099 | 0.1952 | 1.4409 | [0.17673865620576676, 0.21171961551303742] |
| random_same_k_0 | 4 | 1.2208 | 1.1052 | 0.3301 | [1.1929465732565006, 1.2469656433951164] |
| random_same_k_1 | 4 | 0.0571 | 0.1781 | 1.8062 | [0.15926263671552368, 0.19750120789993877] |
| random_same_k_2 | 4 | 1.1817 | 1.0897 | 0.5124 | [1.145893513875385, 1.2141662122367909] |
| random_same_k_3 | 4 | 1.1817 | 1.0897 | 0.5124 | [1.145893513875385, 1.2141662122367909] |
| random_same_k_4 | 4 | 0.0571 | 0.1781 | 1.8062 | [0.15926263671552368, 0.19750120789993877] |
| validation_best_random_same_k | 4 | 0.0571 | 0.1781 | 1.8062 | [0.15926263671552368, 0.19750120789993877] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.22247970037949802, [0.19804655430696969, 0.2459386385021534]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.15290725751187512, [0.1399098440631083, 0.16594094076330484]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
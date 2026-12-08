# Conditional group sufficiency and necessity

Motif: `arcc_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 22), (6, 'down_proj', 14), (6, 'down_proj', 16), (6, 'down_proj', 9)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.5175 | 0.3600 | 0.4637 | [0.4318283500153822, 0.6916892102456124] |
| original_graph | 4 | 0.5175 | 0.3600 | 0.4637 | [0.4318283500153822, 0.6916892102456124] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.5965 | [0.0, 0.0] |
| best_single | 1 | 1.0798 | 0.8309 | 0.3997 | [1.0005906760237642, 1.2360337665303744] |
| singleton_ranking_same_k | 4 | 1.1958 | 0.6522 | 0.4075 | [1.074008631391746, 1.4569076991105763] |
| greedy_same_k | 4 | 1.1958 | 0.6522 | 0.4075 | [1.074008631391746, 1.4569076991105763] |
| unrestricted_same_k | 4 | 0.5175 | 0.3600 | 0.4637 | [0.4318283500153822, 0.6916892102456124] |
| random_same_k_0 | 4 | 1.5940 | 1.3764 | 0.5508 | [1.4029397437506959, 2.034805370922154] |
| random_same_k_1 | 4 | 0.8978 | 0.6592 | 0.7615 | [0.7378736613925866, 1.1566541693825942] |
| random_same_k_2 | 4 | 1.2064 | 0.7141 | 0.6772 | [1.043736106269915, 1.567793706373414] |
| random_same_k_3 | 4 | 1.2064 | 0.7141 | 0.6772 | [1.043736106269915, 1.567793706373414] |
| random_same_k_4 | 4 | 0.8978 | 0.6592 | 0.7615 | [0.7378736613925866, 1.1566541693825942] |
| validation_best_random_same_k | 4 | 0.8978 | 0.6592 | 0.7615 | [0.7378736613925866, 1.1566541693825942] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.5845901513404338, [0.4052660879676526, 0.7255147379580072]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.30340667793476744, [0.25115602666765907, 0.3484352145049893]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
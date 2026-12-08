# Conditional group sufficiency and necessity

Motif: `arcc_up_proj_band2_L35`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(34, 'up_proj', 0), (34, 'down_proj', 2)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.1095 | 0.1431 | 1.3574 | [0.12429376192942286, 0.1600739831405948] |
| original_graph | 4 | 0.0178 | 0.0339 | 1.4751 | [0.027287469000043953, 0.04000523071712515] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.4243 | [0.0, 0.0] |
| best_single | 1 | 0.1144 | 0.1745 | 1.4134 | [0.15915746845648535, 0.19154497030486686] |
| singleton_ranking_same_k | 2 | 0.1047 | 0.1524 | 1.5214 | [0.13360889148557106, 0.17441759246613198] |
| greedy_same_k | 2 | 0.1095 | 0.1431 | 1.3574 | [0.12429376192942286, 0.1600739831405948] |
| unrestricted_same_k | 2 | 0.1095 | 0.1431 | 1.3574 | [0.12429376192942286, 0.1600739831405948] |
| random_same_k_0 | 2 | 0.9419 | 0.9257 | 0.2013 | [0.9314910947726329, 0.9540996630361334] |
| random_same_k_1 | 2 | 0.2443 | 0.1701 | 1.4238 | [0.22776869494843682, 0.2623102596663057] |
| random_same_k_2 | 2 | 1.0239 | 0.7778 | 0.2709 | [1.006586018912556, 1.0466384655598537] |
| random_same_k_3 | 2 | 1.0239 | 0.7778 | 0.2709 | [1.006586018912556, 1.0466384655598537] |
| random_same_k_4 | 2 | 0.2443 | 0.1701 | 1.4238 | [0.22776869494843682, 0.2623102596663057] |
| validation_best_random_same_k | 2 | 0.2443 | 0.1701 | 1.4238 | [0.22776869494843682, 0.2623102596663057] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.17453817112217998, [0.15915746845648535, 0.19154497030486686]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.11436084677410527, [0.0959117525867513, 0.13374330303997584]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
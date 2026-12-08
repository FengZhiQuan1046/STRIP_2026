# Conditional group sufficiency and necessity

Motif: `hellaswag_up_proj_band1_L21`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(20, 'down_proj', 0), (20, 'up_proj', 15), (20, 'down_proj', 9), (20, 'up_proj', 0)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3409 | 0.3434 | 0.3460 | [0.24504853197494755, 0.5217018512606368] |
| original_graph | 4 | 0.3409 | 0.3434 | 0.3460 | [0.24504853197494755, 0.5217018512606368] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.3285 | [0.0, 0.0] |
| best_single | 1 | 0.7533 | 0.7424 | 0.1175 | [0.6400532817823819, 0.9675669054525693] |
| singleton_ranking_same_k | 4 | 0.7771 | 1.1207 | 0.3251 | [0.8045689491015486, 1.6772252550296989] |
| greedy_same_k | 4 | 1.0080 | 0.7442 | 0.4435 | [0.9408115331508077, 1.139597211394412] |
| unrestricted_same_k | 4 | 0.3409 | 0.3434 | 0.3460 | [0.24504853197494755, 0.5217018512606368] |
| random_same_k_0 | 4 | 1.0080 | 0.7442 | 0.4435 | [0.9408115331508077, 1.139597211394412] |
| random_same_k_1 | 4 | 0.3975 | 0.5237 | 0.3129 | [0.3788253261116853, 0.7853316557704969] |
| random_same_k_2 | 4 | 1.4309 | 1.1307 | 0.4779 | [1.208531420616847, 1.8274268580102475] |
| random_same_k_3 | 4 | 1.4309 | 1.1307 | 0.4779 | [1.208531420616847, 1.8274268580102475] |
| random_same_k_4 | 4 | 0.3975 | 0.5237 | 0.3129 | [0.3788253261116853, 0.7853316557704969] |
| validation_best_random_same_k | 4 | 0.3975 | 0.5237 | 0.3129 | [0.3788253261116853, 0.7853316557704969] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.5525941712418394, [0.41599463014866733, 0.7033994876393287]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.5053069829437113, [0.39875650152252573, 0.6481493397851067]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
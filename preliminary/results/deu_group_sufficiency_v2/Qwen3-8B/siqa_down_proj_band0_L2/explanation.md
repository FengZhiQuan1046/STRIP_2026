# Conditional group sufficiency and necessity

Motif: `siqa_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0), (1, 'up_proj', 0), (1, 'down_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1468 | 0.1494 | 3.9355 | [0.13869199547917355, 0.16777276454711296] |
| original_graph | 4 | 0.0301 | 0.0530 | 3.7576 | [0.0432049507505955, 0.06392140609456279] |
| all_pool | 6 | 0.0000 | 0.0000 | 3.7277 | [0.0, 0.0] |
| best_single | 1 | 0.4443 | 0.5437 | 4.2463 | [0.5240294438259717, 0.5625737723348788] |
| singleton_ranking_same_k | 3 | 0.2511 | 0.5280 | 6.4442 | [0.4649096592701868, 0.5946429984160061] |
| greedy_same_k | 3 | 0.4368 | 0.3921 | 3.7245 | [0.41826117302690025, 0.45740238679353423] |
| unrestricted_same_k | 3 | 0.1468 | 0.1494 | 3.9355 | [0.13869199547917355, 0.16777276454711296] |
| random_same_k_0 | 3 | 0.5142 | 0.4933 | 3.9316 | [0.4919426811879706, 0.5424287267256661] |
| random_same_k_1 | 3 | 0.2868 | 1.0247 | 8.0302 | [0.9478604369119814, 1.1063903627911376] |
| random_same_k_2 | 3 | 2.3831 | 0.7105 | 6.6558 | [2.239793005458743, 2.55933503395987] |
| random_same_k_3 | 3 | 0.6217 | 0.5910 | 2.1933 | [0.6024197559611151, 0.6412790321343369] |
| random_same_k_4 | 3 | 0.2868 | 1.0247 | 8.0302 | [0.9478604369119814, 1.1063903627911376] |
| validation_best_random_same_k | 3 | 0.5142 | 0.4933 | 3.9316 | [0.4919426811879706, 0.5424287267256661] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.45468160846341155, [0.39408246836576183, 0.5191517045083487]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.17730781848813254, [0.15421282583466944, 0.19937558733776473]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
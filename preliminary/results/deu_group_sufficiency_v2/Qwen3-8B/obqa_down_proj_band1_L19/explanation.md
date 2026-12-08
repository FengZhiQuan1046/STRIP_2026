# Conditional group sufficiency and necessity

Motif: `obqa_down_proj_band1_L19`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(18, 'down_proj', 0), (18, 'down_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.1207 | 0.1182 | 0.8602 | [0.09044669413615254, 0.1551110841519154] |
| original_graph | 4 | 0.0530 | 0.0613 | 0.7578 | [0.04291912472422795, 0.08135105426169931] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.7353 | [0.0, 0.0] |
| best_single | 1 | 0.3795 | 0.3885 | 0.4451 | [0.3317425165868117, 0.44985103227562084] |
| singleton_ranking_same_k | 2 | 0.1207 | 0.1182 | 0.8602 | [0.09044669413615254, 0.1551110841519154] |
| greedy_same_k | 2 | 0.1207 | 0.1182 | 0.8602 | [0.09044669413615254, 0.1551110841519154] |
| unrestricted_same_k | 2 | 0.1207 | 0.1182 | 0.8602 | [0.09044669413615254, 0.1551110841519154] |
| random_same_k_0 | 2 | 1.1126 | 1.1504 | 0.1585 | [1.1264403158166387, 1.1827380964617071] |
| random_same_k_1 | 2 | 0.2059 | 0.2056 | 0.3886 | [0.17746404082707934, 0.23593815248260142] |
| random_same_k_2 | 2 | 0.8579 | 0.8545 | 0.6202 | [0.8214492630492416, 0.9073128185190598] |
| random_same_k_3 | 2 | 0.8579 | 0.8545 | 0.6202 | [0.8214492630492416, 0.9073128185190598] |
| random_same_k_4 | 2 | 0.2059 | 0.2056 | 0.3886 | [0.17746404082707934, 0.23593815248260142] |
| validation_best_random_same_k | 2 | 0.2059 | 0.2056 | 0.3886 | [0.17746404082707934, 0.23593815248260142] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.388549183952168, [0.3317425165868117, 0.44985103227562084]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.37945631603902474, [0.329436126343632, 0.4260707207122791]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
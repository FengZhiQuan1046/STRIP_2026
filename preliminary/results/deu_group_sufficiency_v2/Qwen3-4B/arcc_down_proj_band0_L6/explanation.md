# Conditional group sufficiency and necessity

Motif: `arcc_down_proj_band0_L6`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(5, 'up_proj', 10), (5, 'down_proj', 0), (5, 'up_proj', 2559), (5, 'up_proj', 8)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1501 | 0.1117 | 0.8913 | [0.13437029903273154, 0.16665436178837162] |
| original_graph | 4 | 0.1501 | 0.1117 | 0.8913 | [0.13437029903273154, 0.16665436178837162] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.8647 | [0.0, 0.0] |
| best_single | 1 | 0.5948 | 0.9018 | 0.8264 | [0.8128860460219312, 1.0029137137293016] |
| singleton_ranking_same_k | 4 | 0.4177 | 0.6818 | 0.8656 | [0.6076943413442882, 0.7737524517631518] |
| greedy_same_k | 4 | 0.1501 | 0.1117 | 0.8913 | [0.13437029903273154, 0.16665436178837162] |
| unrestricted_same_k | 4 | 0.1501 | 0.1117 | 0.8913 | [0.13437029903273154, 0.16665436178837162] |
| random_same_k_0 | 4 | 0.3901 | 0.4430 | 0.7596 | [0.41257362523816865, 0.4820375935749879] |
| random_same_k_1 | 4 | 0.2670 | 0.3993 | 0.9028 | [0.3287703981596061, 0.4743080543014291] |
| random_same_k_2 | 4 | 0.3061 | 0.3577 | 0.8462 | [0.3158614206371259, 0.40808701416373744] |
| random_same_k_3 | 4 | 0.3061 | 0.3577 | 0.8462 | [0.3158614206371259, 0.40808701416373744] |
| random_same_k_4 | 4 | 0.2670 | 0.3993 | 0.9028 | [0.3287703981596061, 0.4743080543014291] |
| validation_best_random_same_k | 4 | 0.3061 | 0.3577 | 0.8462 | [0.3158614206371259, 0.40808701416373744] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.2986977802693, [0.26604919041716996, 0.3360266918336546]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.26346154511044717, [0.23974855250863705, 0.2883455373334898]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
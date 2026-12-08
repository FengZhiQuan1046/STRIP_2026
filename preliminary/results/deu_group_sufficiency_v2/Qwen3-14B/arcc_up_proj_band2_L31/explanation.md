# Conditional group sufficiency and necessity

Motif: `arcc_up_proj_band2_L31`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(30, 'down_proj', 1), (30, 'up_proj', 1), (30, 'down_proj', 5), (30, 'up_proj', 4)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0842 | 0.0577 | 0.2599 | [0.06300537354806356, 0.10928100142727946] |
| original_graph | 4 | 0.0842 | 0.0577 | 0.2599 | [0.06300537354806356, 0.10928100142727946] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.2676 | [0.0, 0.0] |
| best_single | 1 | 0.9766 | 0.9791 | 0.0176 | [0.9707991042862246, 0.9866591194214731] |
| singleton_ranking_same_k | 4 | 1.0464 | 1.5561 | 0.2333 | [1.4175250989291954, 1.7432019981318305] |
| greedy_same_k | 4 | 1.0464 | 1.5561 | 0.2333 | [1.4175250989291954, 1.7432019981318305] |
| unrestricted_same_k | 4 | 0.0842 | 0.0577 | 0.2599 | [0.06300537354806356, 0.10928100142727946] |
| random_same_k_0 | 4 | 2.6328 | 2.2868 | 0.3698 | [2.333154137778149, 3.0323975736189133] |
| random_same_k_1 | 4 | 0.4216 | 0.4473 | 0.3293 | [0.3894454135987964, 0.5207053232228992] |
| random_same_k_2 | 4 | 3.2774 | 2.5006 | 0.5505 | [2.8554362994242926, 3.8485004827517546] |
| random_same_k_3 | 4 | 3.2774 | 2.5006 | 0.5505 | [2.8554362994242926, 3.8485004827517546] |
| random_same_k_4 | 4 | 0.4216 | 0.4473 | 0.3293 | [0.3894454135987964, 0.5207053232228992] |
| validation_best_random_same_k | 4 | 0.4216 | 0.4473 | 0.3293 | [0.3894454135987964, 0.5207053232228992] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.4228772651933859, [0.37417528458247323, 0.48593800109241164]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.3855669819382839, [0.3343348705210881, 0.4520581637474943]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
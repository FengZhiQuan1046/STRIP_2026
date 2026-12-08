# Conditional group sufficiency and necessity

Motif: `siqa_down_proj_band2_L35`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(34, 'up_proj', 0), (34, 'down_proj', 0), (34, 'up_proj', 13), (34, 'down_proj', 2)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0490 | 0.1294 | 0.6702 | [0.0947147285054467, 0.17114912707869515] |
| original_graph | 4 | 0.0490 | 0.1294 | 0.6702 | [0.0947147285054467, 0.17114912707869515] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6494 | [0.0, 0.0] |
| best_single | 1 | 0.2177 | 0.3937 | 0.8773 | [0.3327197303152164, 0.4729324436618198] |
| singleton_ranking_same_k | 4 | 0.2879 | 0.4772 | 0.9774 | [0.4124467614087858, 0.5593892400030697] |
| greedy_same_k | 4 | 0.0490 | 0.1294 | 0.6702 | [0.0947147285054467, 0.17114912707869515] |
| unrestricted_same_k | 4 | 0.0490 | 0.1294 | 0.6702 | [0.0947147285054467, 0.17114912707869515] |
| random_same_k_0 | 4 | 1.4799 | 1.3189 | 0.5260 | [1.4229527423829196, 1.55646900566192] |
| random_same_k_1 | 4 | 0.1510 | 0.1689 | 0.7434 | [0.13718318955273695, 0.2101766207139877] |
| random_same_k_2 | 4 | 1.2545 | 1.0948 | 0.4587 | [1.2180426264374697, 1.3024374994312973] |
| random_same_k_3 | 4 | 1.2545 | 1.0948 | 0.4587 | [1.2180426264374697, 1.3024374994312973] |
| random_same_k_4 | 4 | 0.1510 | 0.1689 | 0.7434 | [0.13718318955273695, 0.2101766207139877] |
| validation_best_random_same_k | 4 | 0.1510 | 0.1689 | 0.7434 | [0.13718318955273695, 0.2101766207139877] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.18840826152077889, [0.15756349441376996, 0.21564720335434334]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.13276042066500243, [0.1045136347882761, 0.16126618905427897]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `piqa_down_proj_band2_L31`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(30, 'down_proj', 0), (30, 'up_proj', 0), (30, 'up_proj', 1), (30, 'up_proj', 3)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 1.7454 | 1.0979 | 0.6130 | [1.3692165015785098, 2.1995844439987793] |
| original_graph | 4 | 1.7454 | 1.0979 | 0.6130 | [1.3692165015785098, 2.1995844439987793] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.4947 | [0.0, 0.0] |
| best_single | 1 | 0.4732 | 0.3889 | 0.3782 | [0.3854465536810643, 0.5967279101395804] |
| singleton_ranking_same_k | 4 | 1.0294 | 0.3466 | 0.5814 | [0.8474125816680531, 1.2717056988558781] |
| greedy_same_k | 4 | 1.0294 | 0.3466 | 0.5814 | [0.8474125816680531, 1.2717056988558781] |
| unrestricted_same_k | 4 | 0.2860 | 0.3454 | 0.4799 | [0.26816609529974844, 0.4361457006287541] |
| random_same_k_0 | 4 | 1.8339 | 0.9943 | 0.5205 | [1.3401168960831986, 2.4060050887794873] |
| random_same_k_1 | 4 | 0.4082 | 0.5355 | 0.3820 | [0.45879109274870417, 0.6271504124249929] |
| random_same_k_2 | 4 | 2.0914 | 0.9037 | 0.4782 | [1.6433062164253442, 2.6468496455863764] |
| random_same_k_3 | 4 | 2.0914 | 0.9037 | 0.4782 | [1.6433062164253442, 2.6468496455863764] |
| random_same_k_4 | 4 | 0.4082 | 0.5355 | 0.3820 | [0.45879109274870417, 0.6271504124249929] |
| validation_best_random_same_k | 4 | 0.4082 | 0.5355 | 0.3820 | [0.45879109274870417, 0.6271504124249929] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.4731955470854595, [0.3807859352453706, 0.5967279101395804]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.4731955470854595, [0.36836621895365507, 0.5967279101395804]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
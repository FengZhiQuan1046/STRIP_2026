# Conditional group sufficiency and necessity

Motif: `piqa_down_proj_band2_L24`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(23, 'up_proj', 3), (23, 'up_proj', 1), (23, 'up_proj', 2), (23, 'up_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.2037 | 0.2114 | 0.9409 | [0.17702751444858197, 0.26129466645515426] |
| original_graph | 4 | 0.2037 | 0.2114 | 0.9409 | [0.17702751444858197, 0.26129466645515426] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.8448 | [0.0, 0.0] |
| best_single | 1 | 0.5961 | 0.5659 | 0.4928 | [0.5056718281463457, 0.6633121084169455] |
| singleton_ranking_same_k | 4 | 0.4559 | 0.3866 | 0.8249 | [0.3773721969874413, 0.5381564471002686] |
| greedy_same_k | 4 | 0.2265 | 0.2139 | 0.5876 | [0.16121017032205215, 0.28026297494999464] |
| unrestricted_same_k | 4 | 0.2037 | 0.2114 | 0.9409 | [0.17702751444858197, 0.26129466645515426] |
| random_same_k_0 | 4 | 0.7408 | 0.7950 | 0.6145 | [0.6606513057218169, 0.9574655805574922] |
| random_same_k_1 | 4 | 0.2901 | 0.2200 | 0.7181 | [0.24446237305778837, 0.338244272235918] |
| random_same_k_2 | 4 | 0.5085 | 0.5420 | 0.5795 | [0.4284110596082666, 0.6702514674019426] |
| random_same_k_3 | 4 | 0.5085 | 0.5420 | 0.5795 | [0.4284110596082666, 0.6702514674019426] |
| random_same_k_4 | 4 | 0.2901 | 0.2200 | 0.7181 | [0.24446237305778837, 0.338244272235918] |
| validation_best_random_same_k | 4 | 0.2901 | 0.2200 | 0.7181 | [0.24446237305778837, 0.338244272235918] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.21354863578542915, [0.1925318774816491, 0.2293537223619151]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.157354956656961, [0.1284143065731133, 0.17874151826252777]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
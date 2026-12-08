# Conditional group sufficiency and necessity

Motif: `hellaswag_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0), (1, 'up_proj', 0), (1, 'down_proj', 2), (1, 'down_proj', 11)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.2546 | 0.3513 | 2.2647 | [0.26783063762945664, 0.5316305267951237] |
| original_graph | 4 | 0.2546 | 0.3513 | 2.2647 | [0.26783063762945664, 0.5316305267951237] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.9088 | [0.0, 0.0] |
| best_single | 1 | 0.4832 | 0.5770 | 1.0169 | [0.41253258370557994, 0.6607490495747401] |
| singleton_ranking_same_k | 4 | 0.2546 | 0.3513 | 2.2647 | [0.26783063762945664, 0.5316305267951237] |
| greedy_same_k | 4 | 0.2037 | 0.2292 | 2.2052 | [0.18750143476751577, 0.3340280752802414] |
| unrestricted_same_k | 4 | 0.0712 | 0.1749 | 1.8264 | [0.15121460912391324, 0.19100024859218792] |
| random_same_k_0 | 4 | 1.0071 | 0.5289 | 2.2162 | [0.9408680001360393, 1.052543171124419] |
| random_same_k_1 | 4 | 0.0712 | 0.1749 | 1.8264 | [0.15121460912391324, 0.19100024859218792] |
| random_same_k_2 | 4 | 0.6636 | 0.2599 | 1.9967 | [0.579413079701463, 0.7017118067376427] |
| random_same_k_3 | 4 | 0.6636 | 0.2599 | 1.9967 | [0.579413079701463, 0.7017118067376427] |
| random_same_k_4 | 4 | 0.0712 | 0.1749 | 1.8264 | [0.15121460912391324, 0.19100024859218792] |
| validation_best_random_same_k | 4 | 0.0712 | 0.1749 | 1.8264 | [0.15121460912391324, 0.19100024859218792] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.24609298944782498, [0.1768689171996893, 0.32628667511166554]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.18528100340192996, [0.15214134078326977, 0.20040626911434778]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
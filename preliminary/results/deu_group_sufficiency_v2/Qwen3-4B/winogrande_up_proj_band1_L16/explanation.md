# Conditional group sufficiency and necessity

Motif: `winogrande_up_proj_band1_L16`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(15, 'down_proj', 0), (15, 'up_proj', 0), (15, 'up_proj', 54)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1947 | 0.1723 | 0.6384 | [0.16721684039858903, 0.22145946514000922] |
| original_graph | 4 | 0.0494 | 0.0784 | 0.7340 | [0.06265207455834844, 0.09179979961079762] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.7164 | [0.0, 0.0] |
| best_single | 1 | 0.4624 | 0.4346 | 0.6394 | [0.4403624341748561, 0.4839667714759884] |
| singleton_ranking_same_k | 3 | 0.1947 | 0.1723 | 0.6384 | [0.16721684039858903, 0.22145946514000922] |
| greedy_same_k | 3 | 0.1947 | 0.1723 | 0.6384 | [0.16721684039858903, 0.22145946514000922] |
| unrestricted_same_k | 3 | 0.1947 | 0.1723 | 0.6384 | [0.16721684039858903, 0.22145946514000922] |
| random_same_k_0 | 3 | 0.4562 | 0.4367 | 0.5999 | [0.4367824177076017, 0.4756873966334497] |
| random_same_k_1 | 3 | 0.2123 | 0.1539 | 0.7513 | [0.19640067369565134, 0.22693278972915762] |
| random_same_k_2 | 3 | 0.3096 | 0.2729 | 0.5914 | [0.28367446346355907, 0.33401208002795635] |
| random_same_k_3 | 3 | 0.7583 | 0.7236 | 0.3136 | [0.7366750899206805, 0.7805527767678777] |
| random_same_k_4 | 3 | 0.2123 | 0.1539 | 0.7513 | [0.19640067369565134, 0.22693278972915762] |
| validation_best_random_same_k | 3 | 0.2123 | 0.1539 | 0.7513 | [0.19640067369565134, 0.22693278972915762] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.31110005155159176, [0.2849975909087475, 0.3365797503156573]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.31110005155159176, [0.2849975909087475, 0.3365797503156573]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
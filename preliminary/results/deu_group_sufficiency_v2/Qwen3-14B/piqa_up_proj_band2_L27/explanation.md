# Conditional group sufficiency and necessity

Motif: `piqa_up_proj_band2_L27`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(26, 'down_proj', 0), (26, 'up_proj', 8), (26, 'up_proj', 0), (26, 'down_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1326 | 0.1187 | 0.6305 | [0.08801399419684836, 0.1769405243480082] |
| original_graph | 4 | 0.1326 | 0.1187 | 0.6305 | [0.08801399419684836, 0.1769405243480082] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6129 | [0.0, 0.0] |
| best_single | 1 | 0.4522 | 0.5497 | 0.4358 | [0.4486611796020712, 0.6635598085097376] |
| singleton_ranking_same_k | 4 | 0.7435 | 0.8323 | 0.3780 | [0.6958687096552226, 1.0009330720629257] |
| greedy_same_k | 4 | 0.7435 | 0.8323 | 0.3780 | [0.6958687096552226, 1.0009330720629257] |
| unrestricted_same_k | 4 | 0.1326 | 0.1187 | 0.6305 | [0.08801399419684836, 0.1769405243480082] |
| random_same_k_0 | 4 | 1.3533 | 1.4057 | 0.3504 | [1.2150342425568497, 1.63087944484775] |
| random_same_k_1 | 4 | 0.8920 | 0.9652 | 0.7663 | [0.8218557627677197, 1.1505899083212319] |
| random_same_k_2 | 4 | 1.2745 | 1.4502 | 0.5644 | [1.271246116726119, 1.6680566432331838] |
| random_same_k_3 | 4 | 1.2745 | 1.4502 | 0.5644 | [1.271246116726119, 1.6680566432331838] |
| random_same_k_4 | 4 | 0.8920 | 0.9652 | 0.7663 | [0.8218557627677197, 1.1505899083212319] |
| validation_best_random_same_k | 4 | 0.8920 | 0.9652 | 0.7663 | [0.8218557627677197, 1.1505899083212319] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.5496535964485232, [0.4486611796020712, 0.6635598085097376]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.45216632689197345, [0.35677013645249095, 0.5439355635227782]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
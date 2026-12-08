# Conditional group sufficiency and necessity

Motif: `piqa_up_proj_band2_L24`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(23, 'up_proj', 2), (23, 'up_proj', 4), (23, 'down_proj', 0), (23, 'up_proj', 7)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1470 | 0.1640 | 0.1477 | [0.12525276111521394, 0.2060322271206658] |
| original_graph | 4 | 0.1470 | 0.1640 | 0.1477 | [0.12525276111521394, 0.2060322271206658] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.1638 | [0.0, 0.0] |
| best_single | 1 | 0.7559 | 0.7386 | 0.1408 | [0.7000835476909919, 0.8197851421654044] |
| singleton_ranking_same_k | 4 | 0.5739 | 0.6624 | 0.2391 | [0.617152556819682, 0.7126667414672289] |
| greedy_same_k | 4 | 0.5739 | 0.6624 | 0.2391 | [0.617152556819682, 0.7126667414672289] |
| unrestricted_same_k | 4 | 0.1470 | 0.1640 | 0.1477 | [0.12525276111521394, 0.2060322271206658] |
| random_same_k_0 | 4 | 1.1830 | 1.2487 | 0.1991 | [1.1743964164602887, 1.3438142747223394] |
| random_same_k_1 | 4 | 0.7750 | 0.8222 | 0.1613 | [0.6946692122360459, 0.9518572583844398] |
| random_same_k_2 | 4 | 1.4026 | 1.4926 | 0.1662 | [1.3860250917594008, 1.6282689044857492] |
| random_same_k_3 | 4 | 1.4026 | 1.4926 | 0.1662 | [1.3860250917594008, 1.6282689044857492] |
| random_same_k_4 | 4 | 0.7750 | 0.8222 | 0.1613 | [0.6946692122360459, 0.9518572583844398] |
| validation_best_random_same_k | 4 | 0.7750 | 0.8222 | 0.1613 | [0.6946692122360459, 0.9518572583844398] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.6518640509627608, [0.5765103864266394, 0.6826292989679282]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.5798533579274964, [0.5230394963785719, 0.6160744046740836]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
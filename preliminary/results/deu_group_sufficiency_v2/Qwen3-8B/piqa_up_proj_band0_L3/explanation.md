# Conditional group sufficiency and necessity

Motif: `piqa_up_proj_band0_L3`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(2, 'up_proj', 4), (2, 'down_proj', 2), (2, 'up_proj', 0), (2, 'up_proj', 5)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1498 | 0.1806 | 4.8857 | [0.14680992658070446, 0.2179910575888315] |
| original_graph | 4 | 0.1498 | 0.1806 | 4.8857 | [0.14680992658070446, 0.2179910575888315] |
| all_pool | 6 | 0.0000 | 0.0000 | 3.5765 | [0.0, 0.0] |
| best_single | 1 | 0.5906 | 0.5039 | 4.5034 | [0.5276211597272457, 0.6632112669142228] |
| singleton_ranking_same_k | 4 | 0.0944 | 0.1882 | 4.6625 | [0.15633718893168674, 0.2305456468708546] |
| greedy_same_k | 4 | 0.0944 | 0.1882 | 4.6625 | [0.15633718893168674, 0.2305456468708546] |
| unrestricted_same_k | 4 | 0.1123 | 0.1895 | 3.6717 | [0.16325352319133796, 0.21595565306376577] |
| random_same_k_0 | 4 | 0.9428 | 0.7833 | 2.5533 | [0.8626613273164928, 1.0321097551733067] |
| random_same_k_1 | 4 | 0.3872 | 0.3107 | 4.2584 | [0.321905736574245, 0.4587920078885457] |
| random_same_k_2 | 4 | 0.2862 | 0.4992 | 3.9408 | [0.4338649573522741, 0.5718092349515487] |
| random_same_k_3 | 4 | 0.2862 | 0.4992 | 3.9408 | [0.4338649573522741, 0.5718092349515487] |
| random_same_k_4 | 4 | 0.3872 | 0.3107 | 4.2584 | [0.321905736574245, 0.4587920078885457] |
| validation_best_random_same_k | 4 | 0.3872 | 0.3107 | 4.2584 | [0.321905736574245, 0.4587920078885457] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.22791399868617515, [0.1894510072168422, 0.27399970787265177]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.14117540119724672, [0.11757500614694857, 0.1724062298484303]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `winogrande_up_proj_band1_L17`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(16, 'down_proj', 0), (16, 'down_proj', 2), (16, 'down_proj', 21), (16, 'up_proj', 10)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.4757 | 0.6152 | 0.4273 | [0.48522214713406714, 0.7580509800228337] |
| original_graph | 4 | 0.4757 | 0.6152 | 0.4273 | [0.48522214713406714, 0.7580509800228337] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.4797 | [0.0, 0.0] |
| best_single | 1 | 1.1500 | 1.0033 | 0.2324 | [0.9442916613218411, 1.3590243371181132] |
| singleton_ranking_same_k | 4 | 1.5446 | 1.4050 | 0.6212 | [1.3365925522337017, 1.770925905361249] |
| greedy_same_k | 4 | 1.5446 | 1.4050 | 0.6212 | [1.3365925522337017, 1.770925905361249] |
| unrestricted_same_k | 4 | 0.6866 | 0.7443 | 0.4729 | [0.570097516222965, 0.9470257588665758] |
| random_same_k_0 | 4 | 2.2801 | 1.9901 | 0.4754 | [2.052806744669849, 2.580328931732447] |
| random_same_k_1 | 4 | 0.6866 | 0.7443 | 0.4729 | [0.570097516222965, 0.9470257588665758] |
| random_same_k_2 | 4 | 2.5272 | 2.3107 | 0.7391 | [2.205374138573861, 2.922122603692139] |
| random_same_k_3 | 4 | 2.5272 | 2.3107 | 0.7391 | [2.205374138573861, 2.922122603692139] |
| random_same_k_4 | 4 | 0.6866 | 0.7443 | 0.4729 | [0.570097516222965, 0.9470257588665758] |
| validation_best_random_same_k | 4 | 0.6866 | 0.7443 | 0.4729 | [0.570097516222965, 0.9470257588665758] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.7041464766079734, [0.5689140990282463, 0.8608660255556787]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.6540033449406043, [0.5039405441243358, 0.8162096373566828]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
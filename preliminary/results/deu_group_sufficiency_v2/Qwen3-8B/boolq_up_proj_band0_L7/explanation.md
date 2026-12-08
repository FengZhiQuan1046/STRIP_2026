# Conditional group sufficiency and necessity

Motif: `boolq_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 0), (6, 'down_proj', 10), (6, 'down_proj', 2), (6, 'down_proj', 32)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3941 | 0.2116 | 1.4732 | [0.36251541760062195, 0.4310893687088155] |
| original_graph | 4 | 0.3941 | 0.2116 | 1.4732 | [0.36251541760062195, 0.4310893687088155] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.5178 | [0.0, 0.0] |
| best_single | 1 | 0.9592 | 0.8026 | 0.7461 | [0.9355800015925079, 0.9800504970089785] |
| singleton_ranking_same_k | 4 | 1.1314 | 1.0893 | 1.1428 | [1.0878180921900866, 1.192084971207964] |
| greedy_same_k | 4 | 1.1314 | 1.0893 | 1.1428 | [1.0878180921900866, 1.192084971207964] |
| unrestricted_same_k | 4 | 0.3941 | 0.2116 | 1.4732 | [0.36251541760062195, 0.4310893687088155] |
| random_same_k_0 | 4 | 1.1314 | 1.0893 | 1.1428 | [1.0878180921900866, 1.192084971207964] |
| random_same_k_1 | 4 | 0.6281 | 0.2350 | 1.3504 | [0.5394337645973585, 0.7240538545671035] |
| random_same_k_2 | 4 | 1.9029 | 0.9640 | 1.8169 | [1.7463437448281092, 2.080304635392433] |
| random_same_k_3 | 4 | 1.9029 | 0.9640 | 1.8169 | [1.7463437448281092, 2.080304635392433] |
| random_same_k_4 | 4 | 0.6281 | 0.2350 | 1.3504 | [0.5394337645973585, 0.7240538545671035] |
| validation_best_random_same_k | 4 | 0.6281 | 0.2350 | 1.3504 | [0.5394337645973585, 0.7240538545671035] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.614501241324513, [0.4969844922591776, 0.7209477191526823]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.614501241324513, [0.4969844922591776, 0.7007590047759538]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
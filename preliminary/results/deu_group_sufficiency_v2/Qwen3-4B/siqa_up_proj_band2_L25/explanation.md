# Conditional group sufficiency and necessity

Motif: `siqa_up_proj_band2_L25`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(24, 'up_proj', 0), (24, 'up_proj', 2), (24, 'down_proj', 0), (24, 'up_proj', 1)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1849 | 0.1761 | 0.6137 | [0.1721238089429593, 0.1989789769495465] |
| original_graph | 4 | 0.1849 | 0.1761 | 0.6137 | [0.1721238089429593, 0.1989789769495465] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.5556 | [0.0, 0.0] |
| best_single | 1 | 0.5300 | 0.5231 | 0.6028 | [0.5034474674452125, 0.5560023346814714] |
| singleton_ranking_same_k | 4 | 0.5638 | 0.5442 | 0.5121 | [0.5382514824914302, 0.5862140160768551] |
| greedy_same_k | 4 | 0.1778 | 0.0913 | 0.8964 | [0.16306145268069924, 0.19270341300620164] |
| unrestricted_same_k | 4 | 0.1778 | 0.0913 | 0.8964 | [0.16306145268069924, 0.19270341300620164] |
| random_same_k_0 | 4 | 1.1119 | 0.9726 | 0.5167 | [1.0911107799737327, 1.1355882605215069] |
| random_same_k_1 | 4 | 0.1778 | 0.0913 | 0.8964 | [0.16306145268069924, 0.19270341300620164] |
| random_same_k_2 | 4 | 0.8690 | 0.8994 | 0.2957 | [0.8664793384793783, 0.9366044713897833] |
| random_same_k_3 | 4 | 0.8690 | 0.8994 | 0.2957 | [0.8664793384793783, 0.9366044713897833] |
| random_same_k_4 | 4 | 0.1778 | 0.0913 | 0.8964 | [0.16306145268069924, 0.19270341300620164] |
| validation_best_random_same_k | 4 | 0.1778 | 0.0913 | 0.8964 | [0.16306145268069924, 0.19270341300620164] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.259648141691832, [0.24278951239879093, 0.2736890154056158]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.259648141691832, [0.24269017399451945, 0.27360821040634914]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
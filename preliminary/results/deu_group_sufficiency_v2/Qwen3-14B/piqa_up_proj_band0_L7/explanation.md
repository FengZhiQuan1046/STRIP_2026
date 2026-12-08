# Conditional group sufficiency and necessity

Motif: `piqa_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 1), (6, 'down_proj', 3), (6, 'down_proj', 2), (6, 'down_proj', 0)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0936 | 0.6693 | 11.4447 | [0.6184131446222788, 0.7343808989192898] |
| original_graph | 4 | 0.0936 | 0.6693 | 11.4447 | [0.6184131446222788, 0.7343808989192898] |
| all_pool | 6 | 0.0000 | 0.0000 | 11.4395 | [0.0, 0.0] |
| best_single | 1 | 0.3817 | 0.9793 | 10.9131 | [0.9688052745725598, 0.9863243868437598] |
| singleton_ranking_same_k | 4 | 0.2672 | 0.9559 | 12.1446 | [0.9283651095610713, 1.0181690044440825] |
| greedy_same_k | 4 | 0.1611 | 0.9921 | 12.0132 | [0.9718499945151011, 1.0172039120623402] |
| unrestricted_same_k | 4 | 0.0936 | 0.6693 | 11.4447 | [0.6184131446222788, 0.7343808989192898] |
| random_same_k_0 | 4 | 0.1611 | 0.9921 | 12.0132 | [0.9718499945151011, 1.0172039120623402] |
| random_same_k_1 | 4 | 0.1062 | 0.9779 | 12.3502 | [0.9540515758038938, 1.0202441768049062] |
| random_same_k_2 | 4 | 0.2177 | 0.9453 | 11.5851 | [0.9243711105142793, 0.9700915066912367] |
| random_same_k_3 | 4 | 0.2177 | 0.9453 | 11.5851 | [0.9243711105142793, 0.9700915066912367] |
| random_same_k_4 | 4 | 0.1062 | 0.9779 | 12.3502 | [0.9540515758038938, 1.0202441768049062] |
| validation_best_random_same_k | 4 | 0.2177 | 0.9453 | 11.5851 | [0.9243711105142793, 0.9700915066912367] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.9547916338022914, [0.9337793258511857, 0.9848413695343644]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.09874700087467683, [0.07402836867640339, 0.134061896164744]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
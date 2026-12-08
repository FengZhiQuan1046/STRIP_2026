# Conditional group sufficiency and necessity

Motif: `hellaswag_down_proj_band1_L17`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(16, 'up_proj', 17), (16, 'up_proj', 23), (16, 'up_proj', 9), (16, 'down_proj', 0)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3301 | 0.2866 | 0.5722 | [0.27290125785017516, 0.40059098619270844] |
| original_graph | 4 | 0.3301 | 0.2866 | 0.5722 | [0.27290125785017516, 0.40059098619270844] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.4826 | [0.0, 0.0] |
| best_single | 1 | 0.6265 | 0.6839 | 0.2195 | [0.532117404491462, 0.8890036613757051] |
| singleton_ranking_same_k | 4 | 0.5759 | 0.7424 | 0.4539 | [0.518155995695742, 1.0434081330108385] |
| greedy_same_k | 4 | 0.4583 | 0.4001 | 0.3959 | [0.35772053960497724, 0.5920409529857584] |
| unrestricted_same_k | 4 | 0.3301 | 0.2866 | 0.5722 | [0.27290125785017516, 0.40059098619270844] |
| random_same_k_0 | 4 | 1.2184 | 1.0683 | 0.2561 | [1.1016778630890791, 1.353600234696309] |
| random_same_k_1 | 4 | 0.4781 | 0.4997 | 0.4254 | [0.37091560710787874, 0.7191999101328803] |
| random_same_k_2 | 4 | 1.1214 | 1.0915 | 0.4451 | [1.033911491484533, 1.2485102547896558] |
| random_same_k_3 | 4 | 1.1214 | 1.0915 | 0.4451 | [1.033911491484533, 1.2485102547896558] |
| random_same_k_4 | 4 | 0.4781 | 0.4997 | 0.4254 | [0.37091560710787874, 0.7191999101328803] |
| validation_best_random_same_k | 4 | 0.4781 | 0.4997 | 0.4254 | [0.37091560710787874, 0.7191999101328803] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.5113005925820391, [0.39787450952529585, 0.6123221198900192]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.49042307734253937, [0.32281831357938, 0.5815951295396936]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
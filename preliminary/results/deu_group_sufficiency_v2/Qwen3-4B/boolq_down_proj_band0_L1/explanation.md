# Conditional group sufficiency and necessity

Motif: `boolq_down_proj_band0_L1`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(0, 'down_proj', 0), (0, 'up_proj', 0), (0, 'down_proj', 2), (0, 'down_proj', 4)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0318 | 0.2102 | 5.5121 | [0.1939650231084552, 0.2271133169414391] |
| original_graph | 4 | 0.0318 | 0.2102 | 5.5121 | [0.1939650231084552, 0.2271133169414391] |
| all_pool | 6 | 0.0000 | 0.0000 | 5.8164 | [0.0, 0.0] |
| best_single | 1 | 0.0927 | 0.7058 | 5.1597 | [0.6865011256211916, 0.7221446322995712] |
| singleton_ranking_same_k | 4 | 0.0348 | 0.1425 | 6.0503 | [0.11600855061089535, 0.16967904003945924] |
| greedy_same_k | 4 | 0.0218 | 0.1387 | 5.6773 | [0.11450435226759306, 0.16018553060583746] |
| unrestricted_same_k | 4 | 0.0318 | 0.2102 | 5.5121 | [0.1939650231084552, 0.2271133169414391] |
| random_same_k_0 | 4 | 0.5824 | 0.9538 | 2.3055 | [0.9472083003354764, 0.9589228058366022] |
| random_same_k_1 | 4 | 0.0348 | 0.1425 | 6.0503 | [0.11600855061089535, 0.16967904003945924] |
| random_same_k_2 | 4 | 0.4180 | 0.9174 | 3.3392 | [0.90761180247228, 0.9262120514250705] |
| random_same_k_3 | 4 | 0.4180 | 0.9174 | 3.3392 | [0.90761180247228, 0.9262120514250705] |
| random_same_k_4 | 4 | 0.0348 | 0.1425 | 6.0503 | [0.11600855061089535, 0.16967904003945924] |
| validation_best_random_same_k | 4 | 0.0348 | 0.1425 | 6.0503 | [0.11600855061089535, 0.16967904003945924] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.2753818165600127, [0.2575924426252948, 0.29156206853733785]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.0377508658675487, [0.034657005438724756, 0.04128388319031635]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
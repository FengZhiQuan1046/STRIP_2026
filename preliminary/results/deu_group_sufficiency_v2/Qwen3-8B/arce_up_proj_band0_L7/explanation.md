# Conditional group sufficiency and necessity

Motif: `arce_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 5), (6, 'down_proj', 20), (6, 'down_proj', 32), (6, 'down_proj', 4)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0474 | 0.0504 | 2.4955 | [0.04523706358520705, 0.06345242574615509] |
| original_graph | 4 | 0.0474 | 0.0504 | 2.4955 | [0.04523706358520705, 0.06345242574615509] |
| all_pool | 6 | 0.0000 | 0.0000 | 2.4888 | [0.0, 0.0] |
| best_single | 1 | 0.5876 | 0.3695 | 1.9496 | [0.5373521824541844, 0.6421025783595152] |
| singleton_ranking_same_k | 4 | 0.9268 | 0.7485 | 2.8471 | [0.8665344317471009, 0.9946201267156235] |
| greedy_same_k | 4 | 0.4097 | 0.1921 | 1.9358 | [0.37044107397414777, 0.4483542759297796] |
| unrestricted_same_k | 4 | 0.0474 | 0.0504 | 2.4955 | [0.04523706358520705, 0.06345242574615509] |
| random_same_k_0 | 4 | 0.9852 | 0.9664 | 2.7969 | [0.9459070885646141, 1.069777348506806] |
| random_same_k_1 | 4 | 0.4316 | 0.3701 | 2.1356 | [0.3992300701222753, 0.4642859162697085] |
| random_same_k_2 | 4 | 1.2002 | 1.0304 | 2.2157 | [1.1264380343361526, 1.2789884976889339] |
| random_same_k_3 | 4 | 1.2002 | 1.0304 | 2.2157 | [1.1264380343361526, 1.2789884976889339] |
| random_same_k_4 | 4 | 0.4316 | 0.3701 | 2.1356 | [0.3992300701222753, 0.4642859162697085] |
| validation_best_random_same_k | 4 | 0.4316 | 0.3701 | 2.1356 | [0.3992300701222753, 0.4642859162697085] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.4374788979177269, [0.399158195629068, 0.47696073432675057]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.4374788979177269, [0.399158195629068, 0.47696073432675057]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
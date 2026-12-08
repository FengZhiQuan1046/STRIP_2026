# Conditional group sufficiency and necessity

Motif: `boolq_up_proj_band0_L7`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(6, 'down_proj', 29), (6, 'down_proj', 5), (6, 'down_proj', 0), (6, 'down_proj', 3)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3587 | 0.1136 | 2.2346 | [0.3374065286198668, 0.3810415150628357] |
| original_graph | 4 | 0.3587 | 0.1136 | 2.2346 | [0.3374065286198668, 0.3810415150628357] |
| all_pool | 6 | 0.0000 | 0.0000 | 2.1440 | [0.0, 0.0] |
| best_single | 1 | 0.7833 | 0.3092 | 2.1900 | [0.7643040950199257, 0.8016075833376397] |
| singleton_ranking_same_k | 4 | 0.2643 | 0.2811 | 2.0756 | [0.2554368225310068, 0.3181988584804758] |
| greedy_same_k | 4 | 0.2711 | 0.2574 | 1.7572 | [0.25201932226747414, 0.3069944320177026] |
| unrestricted_same_k | 4 | 0.2711 | 0.2574 | 1.7572 | [0.25201932226747414, 0.3069944320177026] |
| random_same_k_0 | 4 | 1.1863 | 0.4347 | 1.6703 | [1.144341358365251, 1.2312656089817813] |
| random_same_k_1 | 4 | 0.2643 | 0.2811 | 2.0756 | [0.2554368225310068, 0.3181988584804758] |
| random_same_k_2 | 4 | 0.9125 | 0.2342 | 2.3263 | [0.8718939429670579, 0.9571051983087329] |
| random_same_k_3 | 4 | 0.9125 | 0.2342 | 2.3263 | [0.8718939429670579, 0.9571051983087329] |
| random_same_k_4 | 4 | 0.2643 | 0.2811 | 2.0756 | [0.2554368225310068, 0.3181988584804758] |
| validation_best_random_same_k | 4 | 0.2643 | 0.2811 | 2.0756 | [0.2554368225310068, 0.3181988584804758] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.25500279939597814, [0.23631566889628375, 0.28727633165699906]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.25500279939597814, [0.2215285354683829, 0.28727633165699906]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
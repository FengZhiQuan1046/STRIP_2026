# Conditional group sufficiency and necessity

Motif: `boolq_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0), (1, 'up_proj', 8), (1, 'up_proj', 7), (1, 'up_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0513 | 0.1911 | 4.7205 | [0.16916179346554938, 0.22038057827499555] |
| original_graph | 4 | 0.0513 | 0.1911 | 4.7205 | [0.16916179346554938, 0.22038057827499555] |
| all_pool | 6 | 0.0000 | 0.0000 | 4.6353 | [0.0, 0.0] |
| best_single | 1 | 0.2030 | 0.7349 | 7.0406 | [0.6290920667503871, 0.8576526947240225] |
| singleton_ranking_same_k | 4 | 0.1055 | 1.5197 | 8.5379 | [1.3072108160341023, 1.7229324107776334] |
| greedy_same_k | 4 | 0.0687 | 0.1067 | 4.5277 | [0.09200262499835063, 0.12693146893590215] |
| unrestricted_same_k | 4 | 0.0687 | 0.1067 | 4.5277 | [0.09200262499835063, 0.12693146893590215] |
| random_same_k_0 | 4 | 1.4934 | 0.8005 | 5.0504 | [1.3900736712826944, 1.5854834189705935] |
| random_same_k_1 | 4 | 0.1223 | 0.9501 | 6.8620 | [0.8042644024261412, 1.0924024143500954] |
| random_same_k_2 | 4 | 1.9828 | 0.8830 | 5.1006 | [1.8629857014878652, 2.1230346166688525] |
| random_same_k_3 | 4 | 1.9828 | 0.8830 | 5.1006 | [1.8629857014878652, 2.1230346166688525] |
| random_same_k_4 | 4 | 0.1223 | 0.9501 | 6.8620 | [0.8042644024261412, 1.0924024143500954] |
| validation_best_random_same_k | 4 | 0.1223 | 0.9501 | 6.8620 | [0.8042644024261412, 1.0924024143500954] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.17568728512504733, [0.15885586026628304, 0.1962652935519649]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.06561654019318544, [0.058004256309738544, 0.07714827476650601]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `siqa_down_proj_band2_L35`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(34, 'up_proj', 0), (34, 'down_proj', 2558), (34, 'down_proj', 2)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1182 | 0.1553 | 0.9464 | [0.11820316178742235, 0.18898435058897647] |
| original_graph | 4 | 0.1343 | 0.1913 | 0.8584 | [0.1490225665934507, 0.23101190795145532] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.9328 | [0.0, 0.0] |
| best_single | 1 | 0.4102 | 0.3861 | 0.8243 | [0.38326755374951793, 0.43200247390084684] |
| singleton_ranking_same_k | 3 | 0.0743 | 0.0583 | 1.0320 | [0.06031653300147923, 0.0890238523373557] |
| greedy_same_k | 3 | 0.1182 | 0.1553 | 0.9464 | [0.11820316178742235, 0.18898435058897647] |
| unrestricted_same_k | 3 | 0.1334 | 0.1104 | 0.9312 | [0.12014057581642139, 0.14615625614074715] |
| random_same_k_0 | 3 | 0.8027 | 0.8568 | 0.3350 | [0.8099129785119135, 0.9065183562346103] |
| random_same_k_1 | 3 | 0.2769 | 0.2743 | 0.8950 | [0.25973219680573745, 0.3081779340944699] |
| random_same_k_2 | 3 | 0.7786 | 0.8600 | 0.3578 | [0.7986785026334825, 0.9248460891578819] |
| random_same_k_3 | 3 | 0.1334 | 0.1104 | 0.9312 | [0.12014057581642139, 0.14615625614074715] |
| random_same_k_4 | 3 | 0.2769 | 0.2743 | 0.8950 | [0.25973219680573745, 0.3081779340944699] |
| validation_best_random_same_k | 3 | 0.1334 | 0.1104 | 0.9312 | [0.12014057581642139, 0.14615625614074715] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.2289897249849888, [0.19073868281511464, 0.26225645973607303]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.17306846940069015, [0.14433518895051076, 0.19794829523625873]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
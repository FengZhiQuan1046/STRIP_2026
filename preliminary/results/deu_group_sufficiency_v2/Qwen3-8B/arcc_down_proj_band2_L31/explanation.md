# Conditional group sufficiency and necessity

Motif: `arcc_down_proj_band2_L31`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(30, 'down_proj', 0), (30, 'down_proj', 1), (30, 'up_proj', 0), (30, 'up_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1121 | 0.0832 | 0.2289 | [0.06855034406169423, 0.1603075482356408] |
| original_graph | 4 | 0.1121 | 0.0832 | 0.2289 | [0.06855034406169423, 0.1603075482356408] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.2282 | [0.0, 0.0] |
| best_single | 1 | 0.6277 | 0.5404 | 0.2645 | [0.5346484716857604, 0.7448153188204927] |
| singleton_ranking_same_k | 4 | 0.7068 | 0.3815 | 0.2729 | [0.5866179228661769, 0.833850033625687] |
| greedy_same_k | 4 | 0.7068 | 0.3815 | 0.2729 | [0.5866179228661769, 0.833850033625687] |
| unrestricted_same_k | 4 | 0.1121 | 0.0832 | 0.2289 | [0.06855034406169423, 0.1603075482356408] |
| random_same_k_0 | 4 | 1.6503 | 1.6584 | 0.2307 | [1.383858157270114, 2.0030569491232466] |
| random_same_k_1 | 4 | 0.3588 | 0.3839 | 0.3068 | [0.2949754743813881, 0.4740983746350409] |
| random_same_k_2 | 4 | 2.0544 | 0.6787 | 0.2848 | [1.6345814395836562, 2.522946776501314] |
| random_same_k_3 | 4 | 2.0544 | 0.6787 | 0.2848 | [1.6345814395836562, 2.522946776501314] |
| random_same_k_4 | 4 | 0.3588 | 0.3839 | 0.3068 | [0.2949754743813881, 0.4740983746350409] |
| validation_best_random_same_k | 4 | 0.3588 | 0.3839 | 0.3068 | [0.2949754743813881, 0.4740983746350409] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.4057031539981021, [0.31063556956634264, 0.49571973823198623]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.379352793698632, [0.2923764224619446, 0.4564577566960888]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
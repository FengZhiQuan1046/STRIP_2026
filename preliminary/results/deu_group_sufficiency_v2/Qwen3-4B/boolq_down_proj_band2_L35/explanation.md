# Conditional group sufficiency and necessity

Motif: `boolq_down_proj_band2_L35`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(34, 'up_proj', 0), (34, 'down_proj', 2558), (34, 'down_proj', 0), (34, 'down_proj', 2559)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.2850 | 0.3841 | 0.6798 | [0.3599711645751461, 0.40932234864150807] |
| original_graph | 4 | 0.2850 | 0.3841 | 0.6798 | [0.3599711645751461, 0.40932234864150807] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.7537 | [0.0, 0.0] |
| best_single | 1 | 0.4815 | 0.5463 | 0.5935 | [0.5160069867872359, 0.5790021257660907] |
| singleton_ranking_same_k | 4 | 0.3377 | 0.2474 | 0.7670 | [0.3015937589780798, 0.3818244848619596] |
| greedy_same_k | 4 | 0.2445 | 0.0934 | 0.8215 | [0.22386717989416108, 0.27219857164280853] |
| unrestricted_same_k | 4 | 0.1467 | 0.1968 | 0.7047 | [0.16518928407090122, 0.23183885991026787] |
| random_same_k_0 | 4 | 0.5431 | 0.5541 | 0.3089 | [0.5290742027922372, 0.5838302237260328] |
| random_same_k_1 | 4 | 0.1467 | 0.1968 | 0.7047 | [0.16518928407090122, 0.23183885991026787] |
| random_same_k_2 | 4 | 0.6230 | 0.7737 | 0.2690 | [0.7333399713555294, 0.8259382573751649] |
| random_same_k_3 | 4 | 0.6230 | 0.7737 | 0.2690 | [0.7333399713555294, 0.8259382573751649] |
| random_same_k_4 | 4 | 0.1467 | 0.1968 | 0.7047 | [0.16518928407090122, 0.23183885991026787] |
| validation_best_random_same_k | 4 | 0.1467 | 0.1968 | 0.7047 | [0.16518928407090122, 0.23183885991026787] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.3306612582323671, [0.29775892048117003, 0.3648937332314346]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.17205484296952955, [0.14144230403008565, 0.20145837236499653]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
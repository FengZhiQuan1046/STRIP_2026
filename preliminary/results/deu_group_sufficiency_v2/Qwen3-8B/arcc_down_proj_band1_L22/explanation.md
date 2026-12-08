# Conditional group sufficiency and necessity

Motif: `arcc_down_proj_band1_L22`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(21, 'down_proj', 2), (21, 'down_proj', 0), (21, 'down_proj', 3), (21, 'up_proj', 7)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.5660 | 0.4635 | 0.2786 | [0.4232888270707618, 0.7620884221323483] |
| original_graph | 4 | 0.5660 | 0.4635 | 0.2786 | [0.4232888270707618, 0.7620884221323483] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.2161 | [0.0, 0.0] |
| best_single | 1 | 0.7877 | 0.7242 | 0.0995 | [0.730409878766993, 0.8254442093184434] |
| singleton_ranking_same_k | 4 | 0.5107 | 0.5186 | 0.3422 | [0.4010162080480134, 0.6942247885652841] |
| greedy_same_k | 4 | 0.5660 | 0.4635 | 0.2786 | [0.4232888270707618, 0.7620884221323483] |
| unrestricted_same_k | 4 | 0.3985 | 0.3111 | 0.2588 | [0.33966408630456574, 0.48257906064335876] |
| random_same_k_0 | 4 | 0.7307 | 0.7717 | 0.1638 | [0.5819707524223727, 1.0091965063546013] |
| random_same_k_1 | 4 | 0.3985 | 0.3111 | 0.2588 | [0.33966408630456574, 0.48257906064335876] |
| random_same_k_2 | 4 | 0.5107 | 0.5186 | 0.3422 | [0.4010162080480134, 0.6942247885652841] |
| random_same_k_3 | 4 | 0.5107 | 0.5186 | 0.3422 | [0.4010162080480134, 0.6942247885652841] |
| random_same_k_4 | 4 | 0.3985 | 0.3111 | 0.2588 | [0.33966408630456574, 0.48257906064335876] |
| validation_best_random_same_k | 4 | 0.3985 | 0.3111 | 0.2588 | [0.33966408630456574, 0.48257906064335876] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.5338072305830408, [0.38150147762040854, 0.7059452116528396]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.509536687273391, [0.37015134655252113, 0.6722585737285665]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
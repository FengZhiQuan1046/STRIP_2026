# Conditional group sufficiency and necessity

Motif: `arce_down_proj_band2_L34`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(33, 'down_proj', 0), (33, 'up_proj', 0), (33, 'up_proj', 2), (33, 'up_proj', 9)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1364 | 0.1747 | 1.3755 | [0.14857169271636128, 0.20512824567354762] |
| original_graph | 4 | 0.1364 | 0.1747 | 1.3755 | [0.14857169271636128, 0.20512824567354762] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.2621 | [0.0, 0.0] |
| best_single | 1 | 0.3153 | 0.3232 | 1.3837 | [0.2923408870421171, 0.39428910635977354] |
| singleton_ranking_same_k | 4 | 0.7511 | 0.6673 | 1.1580 | [0.6514756454401757, 0.8747194976755951] |
| greedy_same_k | 4 | 0.4142 | 0.1965 | 1.3171 | [0.33407053844172, 0.500430551821932] |
| unrestricted_same_k | 4 | 0.1364 | 0.1747 | 1.3755 | [0.14857169271636128, 0.20512824567354762] |
| random_same_k_0 | 4 | 0.4142 | 0.1965 | 1.3171 | [0.33407053844172, 0.500430551821932] |
| random_same_k_1 | 4 | 0.2761 | 0.3025 | 1.3645 | [0.2634449090717818, 0.3462816615744017] |
| random_same_k_2 | 4 | 0.7511 | 0.6673 | 1.1580 | [0.6514756454401757, 0.8747194976755951] |
| random_same_k_3 | 4 | 0.7511 | 0.6673 | 1.1580 | [0.6514756454401757, 0.8747194976755951] |
| random_same_k_4 | 4 | 0.2761 | 0.3025 | 1.3645 | [0.2634449090717818, 0.3462816615744017] |
| validation_best_random_same_k | 4 | 0.2761 | 0.3025 | 1.3645 | [0.2634449090717818, 0.3462816615744017] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.2998639280629537, [0.26209793106799134, 0.33905068492390744]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.2998639280629537, [0.26047999866039867, 0.33212869546729173]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
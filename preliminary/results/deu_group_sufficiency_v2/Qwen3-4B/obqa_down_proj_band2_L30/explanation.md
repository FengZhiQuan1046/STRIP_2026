# Conditional group sufficiency and necessity

Motif: `obqa_down_proj_band2_L30`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(29, 'up_proj', 0), (29, 'up_proj', 1), (29, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1363 | 0.0876 | 0.5245 | [0.10634958749866777, 0.16480351513811295] |
| original_graph | 4 | 0.0588 | 0.0561 | 0.3847 | [0.04773245717622834, 0.07112051867201612] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.3775 | [0.0, 0.0] |
| best_single | 1 | 0.4419 | 0.4336 | 0.2797 | [0.39466321497852436, 0.48370857716531945] |
| singleton_ranking_same_k | 3 | 0.3689 | 0.1739 | 0.6004 | [0.3299228968220895, 0.40629746487587415] |
| greedy_same_k | 3 | 0.1363 | 0.0876 | 0.5245 | [0.10634958749866777, 0.16480351513811295] |
| unrestricted_same_k | 3 | 0.1363 | 0.0876 | 0.5245 | [0.10634958749866777, 0.16480351513811295] |
| random_same_k_0 | 3 | 0.6414 | 0.6491 | 0.3340 | [0.5912684082403085, 0.7102566348966186] |
| random_same_k_1 | 3 | 0.2541 | 0.1743 | 0.4387 | [0.22166386583485279, 0.2865938280170523] |
| random_same_k_2 | 3 | 0.7276 | 0.7724 | 0.3075 | [0.7296557319911533, 0.8175205325182604] |
| random_same_k_3 | 3 | 0.4613 | 0.4799 | 0.3086 | [0.43248499570290194, 0.5248776067093041] |
| random_same_k_4 | 3 | 0.2541 | 0.1743 | 0.4387 | [0.22166386583485279, 0.2865938280170523] |
| validation_best_random_same_k | 3 | 0.2541 | 0.1743 | 0.4387 | [0.22166386583485279, 0.2865938280170523] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.3383514974694384, [0.2978870132564119, 0.3790259795907526]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.3383514974694384, [0.2978870132564119, 0.3790259795907526]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
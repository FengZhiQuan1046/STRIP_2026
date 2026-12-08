# Conditional group sufficiency and necessity

Motif: `arcc_up_proj_band1_L18`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(17, 'up_proj', 5), (17, 'up_proj', 22), (17, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1690 | 0.2001 | 0.8748 | [0.18296717030715723, 0.2154561548602709] |
| original_graph | 4 | 0.0372 | 0.0427 | 1.0110 | [0.035435470261358355, 0.052265993849331005] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.0319 | [0.0, 0.0] |
| best_single | 1 | 0.2748 | 0.3784 | 0.7569 | [0.35113602746622347, 0.403195765875836] |
| singleton_ranking_same_k | 3 | 0.1334 | 0.1291 | 1.0125 | [0.11687715713392781, 0.15320462919154118] |
| greedy_same_k | 3 | 0.1334 | 0.1291 | 1.0125 | [0.11687715713392781, 0.15320462919154118] |
| unrestricted_same_k | 3 | 0.1690 | 0.2001 | 0.8748 | [0.18296717030715723, 0.2154561548602709] |
| random_same_k_0 | 3 | 0.9830 | 1.0374 | 0.1687 | [1.0281075829408926, 1.0468693188360376] |
| random_same_k_1 | 3 | 0.7118 | 0.8520 | 0.4547 | [0.8251587166973565, 0.880277501852797] |
| random_same_k_2 | 3 | 0.2842 | 0.3381 | 0.7957 | [0.307863714866769, 0.36763636030265556] |
| random_same_k_3 | 3 | 0.1793 | 0.2454 | 0.8859 | [0.22008046416383123, 0.2710082139273712] |
| random_same_k_4 | 3 | 0.7118 | 0.8520 | 0.4547 | [0.8251587166973565, 0.880277501852797] |
| validation_best_random_same_k | 3 | 0.1793 | 0.2454 | 0.8859 | [0.22008046416383123, 0.2710082139273712] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.24801778259002497, [0.22351863402798658, 0.2724598860709331]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.18157699055411033, [0.1638498198650099, 0.20066873806520577]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
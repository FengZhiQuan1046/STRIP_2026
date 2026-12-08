# Conditional group sufficiency and necessity

Motif: `siqa_down_proj_band1_L19`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(18, 'down_proj', 3), (18, 'down_proj', 0), (18, 'down_proj', 1), (18, 'up_proj', 11)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1018 | 0.0949 | 1.1330 | [0.08304412610586237, 0.1189003968580363] |
| original_graph | 4 | 0.1018 | 0.0949 | 1.1330 | [0.08304412610586237, 0.1189003968580363] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.1885 | [0.0, 0.0] |
| best_single | 1 | 0.4184 | 0.4378 | 0.8018 | [0.4008904000174322, 0.4878859521135881] |
| singleton_ranking_same_k | 4 | 0.6157 | 0.6971 | 0.7368 | [0.6144988132203683, 0.7850635151588028] |
| greedy_same_k | 4 | 0.4844 | 0.4719 | 0.8628 | [0.43721683457525884, 0.5297201659938697] |
| unrestricted_same_k | 4 | 0.1018 | 0.0949 | 1.1330 | [0.08304412610586237, 0.1189003968580363] |
| random_same_k_0 | 4 | 0.4844 | 0.4719 | 0.8628 | [0.43721683457525884, 0.5297201659938697] |
| random_same_k_1 | 4 | 0.3567 | 0.2588 | 1.1723 | [0.3094764772358859, 0.4050469144723155] |
| random_same_k_2 | 4 | 0.5443 | 0.6587 | 1.2722 | [0.5905319602388212, 0.7250612442780611] |
| random_same_k_3 | 4 | 0.5443 | 0.6587 | 1.2722 | [0.5905319602388212, 0.7250612442780611] |
| random_same_k_4 | 4 | 0.3567 | 0.2588 | 1.1723 | [0.3094764772358859, 0.4050469144723155] |
| validation_best_random_same_k | 4 | 0.3567 | 0.2588 | 1.1723 | [0.3094764772358859, 0.4050469144723155] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.33650150151300956, [0.2887433640292838, 0.38643558671177525]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.33650150151300956, [0.2887433640292838, 0.38643558671177525]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `hellaswag_down_proj_band2_L34`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(33, 'up_proj', 0), (33, 'down_proj', 5), (33, 'down_proj', 0), (33, 'up_proj', 12)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0838 | 0.0856 | 0.9396 | [0.06925232091522986, 0.10979426481043784] |
| original_graph | 4 | 0.0838 | 0.0856 | 0.9396 | [0.06925232091522986, 0.10979426481043784] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.9318 | [0.0, 0.0] |
| best_single | 1 | 0.3795 | 0.3564 | 1.0964 | [0.3238576836984791, 0.4682619890795903] |
| singleton_ranking_same_k | 4 | 0.4699 | 0.3364 | 1.0534 | [0.4039232952334415, 0.54995151400855] |
| greedy_same_k | 4 | 0.2448 | 0.2570 | 1.0106 | [0.22986001929811453, 0.29826985518700766] |
| unrestricted_same_k | 4 | 0.0838 | 0.0856 | 0.9396 | [0.06925232091522986, 0.10979426481043784] |
| random_same_k_0 | 4 | 0.9441 | 1.0388 | 0.1191 | [0.9774938508870864, 1.1080219283666943] |
| random_same_k_1 | 4 | 0.3349 | 0.2591 | 1.0170 | [0.2949069620732927, 0.38371553548854515] |
| random_same_k_2 | 4 | 0.9628 | 1.1445 | 0.2184 | [1.0245425206502736, 1.263818376389785] |
| random_same_k_3 | 4 | 0.9628 | 1.1445 | 0.2184 | [1.0245425206502736, 1.263818376389785] |
| random_same_k_4 | 4 | 0.3349 | 0.2591 | 1.0170 | [0.2949069620732927, 0.38371553548854515] |
| validation_best_random_same_k | 4 | 0.3349 | 0.2591 | 1.0170 | [0.2949069620732927, 0.38371553548854515] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.24763847988163182, [0.18616865531926888, 0.30060094054606984]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.24763847988163182, [0.18425601623924764, 0.30053357502428396]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
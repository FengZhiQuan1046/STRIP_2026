# Conditional group sufficiency and necessity

Motif: `boolq_up_proj_band1_L19`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(18, 'up_proj', 9), (18, 'up_proj', 14), (18, 'up_proj', 5), (18, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0462 | 0.0596 | 1.5325 | [0.047956162075702365, 0.0722145947089225] |
| original_graph | 4 | 0.0462 | 0.0596 | 1.5325 | [0.047956162075702365, 0.0722145947089225] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.4953 | [0.0, 0.0] |
| best_single | 1 | 0.6742 | 0.6758 | 0.3607 | [0.6414312325359685, 0.7115889229551682] |
| singleton_ranking_same_k | 4 | 0.2488 | 0.2568 | 1.6257 | [0.2205260578046604, 0.29848174197128563] |
| greedy_same_k | 4 | 0.0462 | 0.0596 | 1.5325 | [0.047956162075702365, 0.0722145947089225] |
| unrestricted_same_k | 4 | 0.0462 | 0.0596 | 1.5325 | [0.047956162075702365, 0.0722145947089225] |
| random_same_k_0 | 4 | 0.2892 | 0.3833 | 1.1054 | [0.35008915227336307, 0.41732588280234173] |
| random_same_k_1 | 4 | 0.3578 | 0.4707 | 0.9612 | [0.4372360793245104, 0.5018333363591022] |
| random_same_k_2 | 4 | 0.2488 | 0.2568 | 1.6257 | [0.2205260578046604, 0.29848174197128563] |
| random_same_k_3 | 4 | 0.2488 | 0.2568 | 1.6257 | [0.2205260578046604, 0.29848174197128563] |
| random_same_k_4 | 4 | 0.3578 | 0.4707 | 0.9612 | [0.4372360793245104, 0.5018333363591022] |
| validation_best_random_same_k | 4 | 0.2488 | 0.2568 | 1.6257 | [0.2205260578046604, 0.29848174197128563] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.26070992785413, [0.2250232261204553, 0.30329411605813694]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.25606984439356856, [0.2230912328596827, 0.2725674558158826]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `winogrande_down_proj_band0_L2`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(1, 'down_proj', 0), (1, 'up_proj', 0), (1, 'up_proj', 1), (1, 'up_proj', 7)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0186 | 0.2174 | 5.4067 | [0.1474799470602465, 0.27103799632650166] |
| original_graph | 4 | 0.0186 | 0.2174 | 5.4067 | [0.1474799470602465, 0.27103799632650166] |
| all_pool | 6 | 0.0000 | 0.0000 | 5.3732 | [0.0, 0.0] |
| best_single | 1 | 0.1922 | 0.2468 | 5.4263 | [0.19688521106905277, 0.2981275670479638] |
| singleton_ranking_same_k | 4 | 0.1887 | 0.3038 | 6.6025 | [0.21982559128582874, 0.39039714262439346] |
| greedy_same_k | 4 | 0.1887 | 0.3038 | 6.6025 | [0.21982559128582874, 0.39039714262439346] |
| unrestricted_same_k | 4 | 0.0269 | 0.0669 | 5.7722 | [0.03740275656641157, 0.09158277837663567] |
| random_same_k_0 | 4 | 1.5631 | 0.8515 | 4.8552 | [1.4543940664221762, 1.662595503268601] |
| random_same_k_1 | 4 | 0.0269 | 0.0669 | 5.7722 | [0.03740275656641157, 0.09158277837663567] |
| random_same_k_2 | 4 | 0.9312 | 0.8895 | 5.1347 | [0.8760448454419896, 1.0021162135127675] |
| random_same_k_3 | 4 | 0.9312 | 0.8895 | 5.1347 | [0.8760448454419896, 1.0021162135127675] |
| random_same_k_4 | 4 | 0.0269 | 0.0669 | 5.7722 | [0.03740275656641157, 0.09158277837663567] |
| validation_best_random_same_k | 4 | 0.0269 | 0.0669 | 5.7722 | [0.03740275656641157, 0.09158277837663567] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.21933826937375106, [0.15068231771350188, 0.24681634527434124]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.02653142399382998, [0.021920407485873462, 0.03086326820091539]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
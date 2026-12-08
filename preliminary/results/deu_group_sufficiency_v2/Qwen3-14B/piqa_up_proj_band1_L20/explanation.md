# Conditional group sufficiency and necessity

Motif: `piqa_up_proj_band1_L20`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(19, 'down_proj', 0), (19, 'up_proj', 2), (19, 'up_proj', 12), (19, 'up_proj', 17)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3390 | 0.3572 | 0.6532 | [0.28502764672659214, 0.4480811055648927] |
| original_graph | 4 | 0.3390 | 0.3572 | 0.6532 | [0.28502764672659214, 0.4480811055648927] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.5700 | [0.0, 0.0] |
| best_single | 1 | 0.1700 | 0.1907 | 0.4306 | [0.16736201864476874, 0.21670410555887276] |
| singleton_ranking_same_k | 4 | 0.4274 | 0.4807 | 0.5281 | [0.4101472035950851, 0.5618236791738989] |
| greedy_same_k | 4 | 0.2080 | 0.1921 | 0.5069 | [0.15668079713022656, 0.26476629134714763] |
| unrestricted_same_k | 4 | 0.1902 | 0.2137 | 0.4716 | [0.1909140434546812, 0.23306845014140165] |
| random_same_k_0 | 4 | 1.0799 | 1.0586 | 0.3692 | [1.0171414266493328, 1.1501968747664109] |
| random_same_k_1 | 4 | 0.2625 | 0.2342 | 0.5204 | [0.22055661321908523, 0.30307475393255234] |
| random_same_k_2 | 4 | 1.0042 | 0.9525 | 0.5448 | [0.9413479158191955, 1.0721593498687492] |
| random_same_k_3 | 4 | 1.0042 | 0.9525 | 0.5448 | [0.9413479158191955, 1.0721593498687492] |
| random_same_k_4 | 4 | 0.2625 | 0.2342 | 0.5204 | [0.22055661321908523, 0.30307475393255234] |
| validation_best_random_same_k | 4 | 0.2625 | 0.2342 | 0.5204 | [0.22055661321908523, 0.30307475393255234] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.19072318939691368, [0.15019391630907164, 0.21298160032941968]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.16999155208478195, [0.14370528284273243, 0.18484755800293418]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
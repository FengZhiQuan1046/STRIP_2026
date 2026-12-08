# Conditional group sufficiency and necessity

Motif: `piqa_down_proj_band1_L20`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(19, 'down_proj', 0), (19, 'up_proj', 4), (19, 'up_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1307 | 0.1285 | 1.6618 | [0.11007110347374076, 0.15843441673301606] |
| original_graph | 4 | 0.0754 | 0.0802 | 1.5580 | [0.06429341227639437, 0.10259941257366895] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.4672 | [0.0, 0.0] |
| best_single | 1 | 0.2820 | 0.5324 | 1.5727 | [0.4959824687213398, 0.5670613954320249] |
| singleton_ranking_same_k | 3 | 0.1875 | 0.1939 | 1.6577 | [0.16100180743554515, 0.23882879358114353] |
| greedy_same_k | 3 | 0.1307 | 0.1285 | 1.6618 | [0.11007110347374076, 0.15843441673301606] |
| unrestricted_same_k | 3 | 0.1307 | 0.1285 | 1.6618 | [0.11007110347374076, 0.15843441673301606] |
| random_same_k_0 | 3 | 0.9076 | 1.0435 | 0.3398 | [1.0239949217190814, 1.06969328762637] |
| random_same_k_1 | 3 | 0.2199 | 0.4465 | 1.4073 | [0.41363338504414787, 0.4766437441472109] |
| random_same_k_2 | 3 | 0.4725 | 0.8307 | 0.6827 | [0.8067393366230614, 0.8615770015567831] |
| random_same_k_3 | 3 | 0.1875 | 0.1939 | 1.6577 | [0.16100180743554515, 0.23882879358114353] |
| random_same_k_4 | 3 | 0.2199 | 0.4465 | 1.4073 | [0.41363338504414787, 0.4766437441472109] |
| validation_best_random_same_k | 3 | 0.1875 | 0.1939 | 1.6577 | [0.16100180743554515, 0.23882879358114353] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.20301647950193247, [0.17157714815044603, 0.24498696172110554]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.20301647950193247, [0.16532974380061494, 0.238680993459469]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
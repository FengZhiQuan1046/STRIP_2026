# Conditional group sufficiency and necessity

Motif: `siqa_up_proj_band1_L23`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(22, 'up_proj', 5), (22, 'up_proj', 9), (22, 'up_proj', 0), (22, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1120 | 0.1160 | 0.6465 | [0.09758403093475006, 0.13596974112660537] |
| original_graph | 4 | 0.1120 | 0.1160 | 0.6465 | [0.09758403093475006, 0.13596974112660537] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6255 | [0.0, 0.0] |
| best_single | 1 | 0.4995 | 0.5370 | 0.3051 | [0.4991439044144958, 0.5736546949904525] |
| singleton_ranking_same_k | 4 | 0.4923 | 0.5351 | 0.4697 | [0.49261805575190887, 0.5790221200723774] |
| greedy_same_k | 4 | 0.2604 | 0.3249 | 0.4772 | [0.2799156629661899, 0.36687398865770793] |
| unrestricted_same_k | 4 | 0.1120 | 0.1160 | 0.6465 | [0.09758403093475006, 0.13596974112660537] |
| random_same_k_0 | 4 | 1.0071 | 1.0678 | 0.3858 | [1.0403156978463513, 1.0967361688882546] |
| random_same_k_1 | 4 | 0.2784 | 0.3575 | 0.5024 | [0.3269921315322243, 0.38440601896728904] |
| random_same_k_2 | 4 | 0.7538 | 0.8099 | 0.5085 | [0.7732788917801647, 0.8507236640723046] |
| random_same_k_3 | 4 | 0.7538 | 0.8099 | 0.5085 | [0.7732788917801647, 0.8507236640723046] |
| random_same_k_4 | 4 | 0.2784 | 0.3575 | 0.5024 | [0.3269921315322243, 0.38440601896728904] |
| validation_best_random_same_k | 4 | 0.2784 | 0.3575 | 0.5024 | [0.3269921315322243, 0.38440601896728904] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.34242132847779594, [0.3009883864728202, 0.37024969267551505]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.25446394396595484, [0.2142723629585266, 0.28601850029662884]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
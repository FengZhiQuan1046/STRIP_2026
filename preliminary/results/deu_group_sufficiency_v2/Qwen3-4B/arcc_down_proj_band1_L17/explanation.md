# Conditional group sufficiency and necessity

Motif: `arcc_down_proj_band1_L17`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(16, 'down_proj', 0), (16, 'up_proj', 17), (16, 'up_proj', 9), (16, 'up_proj', 1)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.1660 | 0.2253 | 1.2114 | [0.13953961810716428, 0.37330381085651376] |
| original_graph | 4 | 0.1660 | 0.2253 | 1.2114 | [0.13953961810716428, 0.37330381085651376] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.2067 | [0.0, 0.0] |
| best_single | 1 | 1.0097 | 0.9941 | 0.0583 | [0.9979716553755518, 1.0267802677389215] |
| singleton_ranking_same_k | 4 | 1.3358 | 0.8103 | 0.4777 | [1.197445841341677, 1.578412515464543] |
| greedy_same_k | 4 | 1.3358 | 0.8103 | 0.4777 | [1.197445841341677, 1.578412515464543] |
| unrestricted_same_k | 4 | 0.1660 | 0.2253 | 1.2114 | [0.13953961810716428, 0.37330381085651376] |
| random_same_k_0 | 4 | 1.6402 | 1.0825 | 0.5213 | [1.475640610716066, 1.971216818570495] |
| random_same_k_1 | 4 | 0.4110 | 0.1813 | 1.1817 | [0.3419988668289495, 0.5129863849606688] |
| random_same_k_2 | 4 | 1.7773 | 0.8489 | 0.7879 | [1.5819210687182685, 2.178813819887594] |
| random_same_k_3 | 4 | 1.7773 | 0.8489 | 0.7879 | [1.5819210687182685, 2.178813819887594] |
| random_same_k_4 | 4 | 0.4110 | 0.1813 | 1.1817 | [0.3419988668289495, 0.5129863849606688] |
| validation_best_random_same_k | 4 | 0.4110 | 0.1813 | 1.1817 | [0.3419988668289495, 0.5129863849606688] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.33299466156170554, [0.2639139366924618, 0.48090758494636165]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.33299466156170554, [0.22808748888145886, 0.45065561852617064]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
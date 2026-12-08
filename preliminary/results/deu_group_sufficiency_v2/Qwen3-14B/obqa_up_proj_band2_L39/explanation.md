# Conditional group sufficiency and necessity

Motif: `obqa_up_proj_band2_L39`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(38, 'up_proj', 0), (38, 'down_proj', 0)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 2 | 0.1725 | 0.1520 | 0.8426 | [0.1625362489329502, 0.18201564686068988] |
| original_graph | 4 | 0.0250 | 0.0286 | 0.9005 | [0.023554740534007183, 0.03389548799471451] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.9083 | [0.0, 0.0] |
| best_single | 1 | 0.1997 | 0.1599 | 0.8334 | [0.18775152413743795, 0.21139431433739544] |
| singleton_ranking_same_k | 2 | 0.1134 | 0.0460 | 0.9664 | [0.10209969073677444, 0.12512609148601253] |
| greedy_same_k | 2 | 0.1725 | 0.1520 | 0.8426 | [0.1625362489329502, 0.18201564686068988] |
| unrestricted_same_k | 2 | 0.1725 | 0.1520 | 0.8426 | [0.1625362489329502, 0.18201564686068988] |
| random_same_k_0 | 2 | 0.9110 | 0.9528 | 0.3200 | [0.9474511340173565, 0.9586811890278487] |
| random_same_k_1 | 2 | 0.1725 | 0.1520 | 0.8426 | [0.1625362489329502, 0.18201564686068988] |
| random_same_k_2 | 2 | 0.8646 | 0.9036 | 0.2258 | [0.8915882594531823, 0.9143326713128642] |
| random_same_k_3 | 2 | 0.8646 | 0.9036 | 0.2258 | [0.8915882594531823, 0.9143326713128642] |
| random_same_k_4 | 2 | 0.1725 | 0.1520 | 0.8426 | [0.1625362489329502, 0.18201564686068988] |
| validation_best_random_same_k | 2 | 0.1725 | 0.1520 | 0.8426 | [0.1625362489329502, 0.18201564686068988] |

## Minimality audit

Proper nonempty subsets checked: 2
Smallest proper-subset joint error, with interval: 0.1996708006790915, [0.18775152413743795, 0.21139431433739544]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.1996708006790915, [0.18775152413743795, 0.21139431433739544]
Lower measured collateral than the full pool at adequate target fidelity: True

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `hellaswag_down_proj_band1_L14`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(13, 'down_proj', 11), (13, 'up_proj', 5), (13, 'up_proj', 2), (13, 'down_proj', 32)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3747 | 0.5056 | 0.5482 | [0.37139207212735637, 0.9249121375548409] |
| original_graph | 4 | 0.3747 | 0.5056 | 0.5482 | [0.37139207212735637, 0.9249121375548409] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.5095 | [0.0, 0.0] |
| best_single | 1 | 0.8868 | 0.8852 | 0.1386 | [0.8097972564257436, 1.185379539538635] |
| singleton_ranking_same_k | 4 | 2.1115 | 1.5450 | 0.2017 | [1.4441107427961783, 3.9963896252813367] |
| greedy_same_k | 4 | 0.6212 | 0.6618 | 0.2143 | [0.48109445192363715, 0.7695495878772662] |
| unrestricted_same_k | 4 | 0.4289 | 0.4413 | 0.4273 | [0.3680863375924847, 0.7078241221443456] |
| random_same_k_0 | 4 | 0.7050 | 0.8212 | 0.4675 | [0.6325692433986343, 0.9944191589711646] |
| random_same_k_1 | 4 | 0.4289 | 0.4413 | 0.4273 | [0.3680863375924847, 0.7078241221443456] |
| random_same_k_2 | 4 | 1.1799 | 1.4921 | 0.4664 | [1.2208319883946348, 2.476724584231082] |
| random_same_k_3 | 4 | 1.1799 | 1.4921 | 0.4664 | [1.2208319883946348, 2.476724584231082] |
| random_same_k_4 | 4 | 0.4289 | 0.4413 | 0.4273 | [0.3680863375924847, 0.7078241221443456] |
| validation_best_random_same_k | 4 | 0.4289 | 0.4413 | 0.4273 | [0.3680863375924847, 0.7078241221443456] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.5488342485531544, [0.3822149890276872, 0.89323582559018]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.5488342485531544, [0.3793661717890296, 0.841451872933618]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
# Conditional group sufficiency and necessity

Motif: `arcc_up_proj_band2_L27`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(26, 'down_proj', 0), (26, 'up_proj', 4), (26, 'up_proj', 1)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 3 | 0.1593 | 0.2000 | 0.2492 | [0.15357034866590483, 0.2518462302469287] |
| original_graph | 4 | 0.1680 | 0.1421 | 0.2739 | [0.1203496057506982, 0.21347316691181625] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.2404 | [0.0, 0.0] |
| best_single | 1 | 0.7666 | 0.7453 | 0.0714 | [0.7271842904469809, 0.8081200136333107] |
| singleton_ranking_same_k | 3 | 0.7602 | 0.7213 | 0.1571 | [0.7128508646708539, 0.8135552955696178] |
| greedy_same_k | 3 | 0.1593 | 0.2000 | 0.2492 | [0.15357034866590483, 0.2518462302469287] |
| unrestricted_same_k | 3 | 0.1593 | 0.2000 | 0.2492 | [0.15357034866590483, 0.2518462302469287] |
| random_same_k_0 | 3 | 0.7773 | 0.8315 | 0.0759 | [0.7852006221443125, 0.8818290066896843] |
| random_same_k_1 | 3 | 0.9535 | 1.2337 | 0.2626 | [1.1632082463372269, 1.3057220319725447] |
| random_same_k_2 | 3 | 0.8807 | 0.5483 | 0.1688 | [0.8300981911733778, 0.9341784601788107] |
| random_same_k_3 | 3 | 0.8197 | 0.7589 | 0.1997 | [0.7619302687905268, 0.8785586450937385] |
| random_same_k_4 | 3 | 0.9535 | 1.2337 | 0.2626 | [1.1632082463372269, 1.3057220319725447] |
| validation_best_random_same_k | 3 | 0.7773 | 0.8315 | 0.0759 | [0.7852006221443125, 0.8818290066896843] |

## Minimality audit

Proper nonempty subsets checked: 6
Smallest proper-subset joint error, with interval: 0.6923921906954537, [0.6323868150004215, 0.7506895995333192]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: True
No proper subset is sufficient by itself, supported: True
Best proper-subset sufficiency error and interval: 0.5886801453382484, [0.5238526055252808, 0.6476330693423922]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
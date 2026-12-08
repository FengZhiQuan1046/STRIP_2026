# Conditional group sufficiency and necessity

Motif: `piqa_up_proj_band1_L17`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(16, 'down_proj', 0), (16, 'down_proj', 1), (16, 'up_proj', 74), (16, 'up_proj', 15)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.3100 | 0.3479 | 0.5715 | [0.27098324738384494, 0.45005990806048435] |
| original_graph | 4 | 0.3100 | 0.3479 | 0.5715 | [0.27098324738384494, 0.45005990806048435] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.5847 | [0.0, 0.0] |
| best_single | 1 | 0.2548 | 0.2944 | 0.5701 | [0.21406500667704875, 0.3994062612953367] |
| singleton_ranking_same_k | 4 | 0.4910 | 0.4398 | 0.5510 | [0.3572309993768776, 0.6765919715778207] |
| greedy_same_k | 4 | 0.3100 | 0.3479 | 0.5715 | [0.27098324738384494, 0.45005990806048435] |
| unrestricted_same_k | 4 | 0.1041 | 0.1222 | 0.5879 | [0.09816595327477201, 0.15101280155797522] |
| random_same_k_0 | 4 | 0.9731 | 0.8765 | 0.3201 | [0.9251620098954362, 1.051034255334555] |
| random_same_k_1 | 4 | 0.2380 | 0.2691 | 0.6216 | [0.21873758530086213, 0.34271615580273834] |
| random_same_k_2 | 4 | 1.0482 | 0.9751 | 0.2812 | [0.9984864726082082, 1.1260524687239948] |
| random_same_k_3 | 4 | 1.0482 | 0.9751 | 0.2812 | [0.9984864726082082, 1.1260524687239948] |
| random_same_k_4 | 4 | 0.2380 | 0.2691 | 0.6216 | [0.21873758530086213, 0.34271615580273834] |
| validation_best_random_same_k | 4 | 0.2380 | 0.2691 | 0.6216 | [0.21873758530086213, 0.34271615580273834] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.24964787798749868, [0.18102735362746952, 0.33966015822719137]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.24964787798749868, [0.1734232218263009, 0.30789466586323083]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
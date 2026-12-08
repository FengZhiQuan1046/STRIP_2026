# Conditional group sufficiency and necessity

Motif: `obqa_up_proj_band1_L20`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(19, 'up_proj', 1), (19, 'down_proj', 0), (19, 'up_proj', 18), (19, 'up_proj', 4)]
Calibration found a compact feasible group: False

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.2261 | 0.2620 | 1.5755 | [0.20599022698568678, 0.32886400661231646] |
| original_graph | 4 | 0.2261 | 0.2620 | 1.5755 | [0.20599022698568678, 0.32886400661231646] |
| all_pool | 6 | 0.0000 | 0.0000 | 1.5350 | [0.0, 0.0] |
| best_single | 1 | 0.3196 | 0.3594 | 1.1175 | [0.32774592848804873, 0.40145341231623566] |
| singleton_ranking_same_k | 4 | 0.2177 | 0.1738 | 1.5121 | [0.17143067856254224, 0.2770924051536953] |
| greedy_same_k | 4 | 0.1490 | 0.1031 | 1.4881 | [0.11869331008133469, 0.18218282927348364] |
| unrestricted_same_k | 4 | 0.1490 | 0.1031 | 1.4881 | [0.11869331008133469, 0.18218282927348364] |
| random_same_k_0 | 4 | 0.4368 | 0.4529 | 1.1054 | [0.4085484436098815, 0.5060657266780065] |
| random_same_k_1 | 4 | 0.2177 | 0.1738 | 1.5121 | [0.17143067856254224, 0.2770924051536953] |
| random_same_k_2 | 4 | 0.3808 | 0.4080 | 1.1518 | [0.3659192987361655, 0.46148798889488396] |
| random_same_k_3 | 4 | 0.3808 | 0.4080 | 1.1518 | [0.3659192987361655, 0.46148798889488396] |
| random_same_k_4 | 4 | 0.2177 | 0.1738 | 1.5121 | [0.17143067856254224, 0.2770924051536953] |
| validation_best_random_same_k | 4 | 0.2177 | 0.1738 | 1.5121 | [0.17143067856254224, 0.2770924051536953] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.2583001299702638, [0.1972018797021706, 0.3203957009548497]
Held-out joint sufficiency/necessity supported: False
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.20740318575324354, [0.15135680388437284, 0.27388853823207704]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
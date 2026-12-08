# Conditional group sufficiency and necessity

Motif: `winogrande_down_proj_band2_L35`

All groups are evaluated on the same exhaustive intervention table, with no learned predictor. Source-pool directions outside the selected group are the only removed directions in the sufficiency condition; the rest of the model stays active.

Selected group: [(34, 'up_proj', 0), (34, 'down_proj', 0), (34, 'up_proj', 13), (34, 'up_proj', 14)]
Calibration found a compact feasible group: True

| Method | Size | Sufficiency error | Necessity coverage error | Monitored collateral | Joint 95% interval |
|---|---:|---:|---:|---:|---|
| graph_minimal | 4 | 0.0185 | 0.0637 | 0.6196 | [0.0516766763092724, 0.07499747834189036] |
| original_graph | 4 | 0.0185 | 0.0637 | 0.6196 | [0.0516766763092724, 0.07499747834189036] |
| all_pool | 6 | 0.0000 | 0.0000 | 0.6194 | [0.0, 0.0] |
| best_single | 1 | 0.2510 | 0.1618 | 0.4442 | [0.2146659142622315, 0.28023097218735227] |
| singleton_ranking_same_k | 4 | 0.2100 | 0.4278 | 0.6213 | [0.3778709555489748, 0.48501114919819216] |
| greedy_same_k | 4 | 0.1183 | 0.1911 | 0.4895 | [0.15518846658839927, 0.2334281667233459] |
| unrestricted_same_k | 4 | 0.1183 | 0.1911 | 0.4895 | [0.15518846658839927, 0.2334281667233459] |
| random_same_k_0 | 4 | 1.1698 | 0.9858 | 0.2454 | [1.1263616830306442, 1.2177152243519551] |
| random_same_k_1 | 4 | 0.1845 | 0.2308 | 0.5636 | [0.21462758248161984, 0.24967261592089732] |
| random_same_k_2 | 4 | 0.9341 | 0.7833 | 0.3318 | [0.9008248330504858, 0.9693388162190046] |
| random_same_k_3 | 4 | 0.9341 | 0.7833 | 0.3318 | [0.9008248330504858, 0.9693388162190046] |
| random_same_k_4 | 4 | 0.1845 | 0.2308 | 0.5636 | [0.21462758248161984, 0.24967261592089732] |
| validation_best_random_same_k | 4 | 0.1845 | 0.2308 | 0.5636 | [0.21462758248161984, 0.24967261592089732] |

## Minimality audit

Proper nonempty subsets checked: 14
Smallest proper-subset joint error, with interval: 0.22562987836202306, [0.1917552543892773, 0.24118470722861715]
Held-out joint sufficiency/necessity supported: True
No proper subset meets BOTH tolerances, supported: False
No proper subset is sufficient by itself, supported: False
Best proper-subset sufficiency error and interval: 0.12363721235602854, [0.1017194367800232, 0.14947264950336286]
Lower measured collateral than the full pool at adequate target fidelity: False

These statements concern the selected downstream coefficient vector, tested prompts and candidate pool. They do not establish absence of all unrelated semantic features, global necessity, or safe pruning.
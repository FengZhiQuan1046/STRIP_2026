# Equal-information tests of multi-direction group sufficiency, necessity and specificity

## What this experiment can establish

This is a training-free replacement for the unequal-information group-versus-single predictor comparison. Every method accesses the same exhaustive calibration intervention table. Same-k controls intervene on exactly as many candidate directions. No regression or SAE is trained. The test asks whether a small group captures a specified local response, whether every smaller subgroup fails, and whether the group transmits fewer monitored side responses. It does not promise a positive result.

## Definitions

U is a local source pool: the old dependency motif's 3–4 parent directions plus two log-singular-value-matched directions outside the original task graph. G is a subset. Z is the original motif's next-layer detector vector; O contains two matched nonmember monitor directions per target. All-position source ablations use the original model. Attention, gates and directions outside U remain active.

$$S_{err}(G)=\frac{\|Z_{-(U\setminus G)}-Z\|_{RMS}}{\|Z_{-U}-Z\|_{RMS}},\quad N_{err}(G)=\frac{\|Z_{-G}-Z_{-U}\|_{RMS}}{\|Z_{-U}-Z\|_{RMS}}.$$

Both errors should be small. S measures recovery when only G remains active within U. N measures whether removing G accounts for the full pool's target disruption, including direction and magnitude; a large arbitrary disruption does not count as success. This is conditional local-pool sufficiency and intervention-effect necessity, not a claim that G alone can run the model or uniquely encodes a human concept. Z coordinates are divided by clean calibration RMS before computing the norm.

$$C(G)=\max\left(\|O_{-G}-O\|_{RMS},\ \|O_{-(U\setminus G)}-O_{-U}\|_{RMS}\right).$$

C records monitored collateral of removal and non-target transmission during restoration, in clean-monitor RMS units. Lower C means less influence on these particular monitors. Nonmember monitors are not known unrelated semantic concepts; low C cannot certify absence of all extra features.

## Fixed protocol and safeguards

- Three Qwen3 checkpoints (4B, 8B, 14B; existing proxy for requested 13B), eight reasoning datasets, 48 previously discovery-selected local motifs per checkpoint. No motifs are chosen by the new test outcomes.
- New prompts use the run_reasoning stripv3 loader; exclude original graph discovery, earlier graph interpretability and the preceding mechanism experiment's cases. Per task: 16 calibration, 8 validation and 16 test examples. The validation split verifies results; only the best-of-five random control uses validation selection, and this is explicitly labeled.
- Enumerate every subset of the 5–6 candidate source directions (32–64 masks). All methods share this table and therefore receive equal experimental information. Complementary masks implement restoration conditions directly. Zero ablation is the clean baseline; full-pool ablation defines the target response.
- Set error tolerance to 0.20 before new test measurements, with sensitivity at 0.10 and 0.30. Require reference effect RMS at least 0.01 on calibration and test; otherwise ratios are treated as weak-reference diagnostics, not success. These are proposed operational thresholds, not thresholds supplied by NaNA.
- graph_minimal searches every nonempty subset of the original graph parents on calibration, chooses the smallest group satisfying both error tolerances, and then minimizes measured collateral within that size. If none is feasible, retain the original group and mark failure. A one-direction result is permitted and does not support a multidimensional claim.
- Same-size controls: singleton-effect ranking, combination-aware greedy selection, unrestricted exhaustive selection within U, five seeded random groups and the validation-best of those random groups. Original group, best single and full pool are descriptive size-changing references, never evidence based merely on having more dimensions.
- On held-out inputs compute paired bootstrap intervals (2,000 prompt resamples). Joint equivalence requires the upper 97.5th percentile of max(S_error,N_error) to be <=0.20. Minimality checks ALL nonempty proper subsets, not only leave-one-out: the lower 2.5th percentile of their minimum joint error must exceed 0.20. We additionally test the minimum proper-subset SUFFICIENCY error alone. This is essential: two redundant alternative paths can be necessary as a joint cut set even though either path is sufficient, which does not justify claiming that both directions are needed to represent the feature. Leave-one-out degradation is also retained. Intervals are exploratory percentile-bootstrap intervals, without adjustment across motifs or models.
- A minimal-specific multi-direction candidate must have at least two members, pass held-out equivalence, reject every proper subset on SUFFICIENCY ALONE within the pool at the tolerance, and have less monitored collateral than the full-pool reference with a positive paired interval. This controls against merely taking more directions, but is still not a universal semantic-interpretability certificate.
- Answer-margin versions of both errors and clean task accuracy are reported separately; output-level support requires full-pool answer-margin disruption RMS >=0.1 and both error upper intervals <=0.20; downstream-only success is not output-level sufficiency or necessity. Full-pool ablation may affect several computations at once. Non-target monitoring and local reference choice limit interpretation.
- All subset outcomes, exact memberships, complement masks, singular-value matches, bootstrap values and raw output margins are retained. Central NPZ storage is ignored; figures, CSV and JSON remain visible.

## Results

### Qwen3-4B

Status: `{'state': 'complete', 'motifs': 48}`

Completed 48 motifs. Held-out local sufficiency + necessity: **18/48**. At least two directions + exhaustive minimality + reduced monitored collateral: **5/48**. These are exploratory, scope-limited counts.

Fixed-group held-out equivalence counts at tolerances 0.10 / 0.20 / 0.30: `{'0.1': 1, '0.2': 18, '0.3': 29}`. Groups are not reselected on test.

![Sufficiency, necessity and minimality](Qwen3-4B/sufficiency_necessity_minimality.png)

![Equal-size paired controls](Qwen3-4B/equal_size_paired_comparisons.png)

![Actual output-level validation](Qwen3-4B/output_sufficiency_necessity.png)

[All metrics](Qwen3-4B/metrics.csv) · [Exact subset audits](Qwen3-4B/summary.json)

| Motif | Selected size | S error | N error | Joint 95% interval | Multi-direction minimal-specific evidence |
|---|---:|---:|---:|---|---|
| [arcc_up_proj_band0_L7](Qwen3-4B/arcc_up_proj_band0_L7/explanation.md) | 4 | 0.593 | 0.400 | [0.5475724628659859, 0.6424963924546159] | False |
| [arcc_up_proj_band1_L23](Qwen3-4B/arcc_up_proj_band1_L23/explanation.md) | 4 | 0.119 | 0.119 | [0.10211693160349798, 0.13852655106987627] | False |
| [arcc_up_proj_band2_L27](Qwen3-4B/arcc_up_proj_band2_L27/explanation.md) | 3 | 0.159 | 0.200 | [0.15357034866590483, 0.2518462302469287] | False |
| [arcc_down_proj_band0_L6](Qwen3-4B/arcc_down_proj_band0_L6/explanation.md) | 4 | 0.150 | 0.112 | [0.13437029903273154, 0.16665436178837162] | False |
| [arcc_down_proj_band1_L17](Qwen3-4B/arcc_down_proj_band1_L17/explanation.md) | 4 | 0.166 | 0.225 | [0.13953961810716428, 0.37330381085651376] | False |
| [arcc_down_proj_band2_L34](Qwen3-4B/arcc_down_proj_band2_L34/explanation.md) | 3 | 0.123 | 0.134 | [0.11117918662426736, 0.1630357181217638] | False |
| [arce_up_proj_band0_L1](Qwen3-4B/arce_up_proj_band0_L1/explanation.md) | 4 | 0.046 | 0.485 | [0.43091029593873353, 0.5369021043622392] | False |
| [arce_up_proj_band1_L18](Qwen3-4B/arce_up_proj_band1_L18/explanation.md) | 3 | 0.156 | 0.162 | [0.1513636404906866, 0.17361268876780295] | True |
| [arce_up_proj_band2_L30](Qwen3-4B/arce_up_proj_band2_L30/explanation.md) | 4 | 0.176 | 0.195 | [0.1697428864674221, 0.2304508911978424] | False |
| [arce_down_proj_band0_L7](Qwen3-4B/arce_down_proj_band0_L7/explanation.md) | 4 | 0.125 | 0.064 | [0.11264910362049234, 0.14055156627484408] | True |
| [arce_down_proj_band1_L21](Qwen3-4B/arce_down_proj_band1_L21/explanation.md) | 4 | 0.384 | 0.305 | [0.35390981248256287, 0.41311319538874847] | False |
| [arce_down_proj_band2_L34](Qwen3-4B/arce_down_proj_band2_L34/explanation.md) | 4 | 0.136 | 0.175 | [0.14857169271636128, 0.20512824567354762] | False |
| [boolq_up_proj_band0_L7](Qwen3-4B/boolq_up_proj_band0_L7/explanation.md) | 4 | 0.359 | 0.114 | [0.3374065286198668, 0.3810415150628357] | False |
| [boolq_up_proj_band1_L19](Qwen3-4B/boolq_up_proj_band1_L19/explanation.md) | 2 | 0.260 | 0.209 | [0.19756752214080553, 0.33001730372908233] | False |
| [boolq_up_proj_band2_L34](Qwen3-4B/boolq_up_proj_band2_L34/explanation.md) | 4 | 0.057 | 0.066 | [0.05636283770476374, 0.07779107116174831] | False |
| [boolq_down_proj_band0_L1](Qwen3-4B/boolq_down_proj_band0_L1/explanation.md) | 4 | 0.032 | 0.210 | [0.1939650231084552, 0.2271133169414391] | False |
| [boolq_down_proj_band1_L23](Qwen3-4B/boolq_down_proj_band1_L23/explanation.md) | 4 | 0.459 | 0.407 | [0.35834439655701333, 0.5743524807354251] | False |
| [boolq_down_proj_band2_L35](Qwen3-4B/boolq_down_proj_band2_L35/explanation.md) | 4 | 0.285 | 0.384 | [0.3599711645751461, 0.40932234864150807] | False |
| [obqa_up_proj_band0_L7](Qwen3-4B/obqa_up_proj_band0_L7/explanation.md) | 4 | 0.616 | 0.236 | [0.5794439507039144, 0.6562975778458281] | False |
| [obqa_up_proj_band1_L18](Qwen3-4B/obqa_up_proj_band1_L18/explanation.md) | 3 | 0.118 | 0.144 | [0.12639147597377026, 0.1633431173217311] | False |
| [obqa_up_proj_band2_L35](Qwen3-4B/obqa_up_proj_band2_L35/explanation.md) | 4 | 0.119 | 0.258 | [0.23147825870092706, 0.2857116426129057] | False |
| [obqa_down_proj_band0_L6](Qwen3-4B/obqa_down_proj_band0_L6/explanation.md) | 4 | 0.164 | 0.130 | [0.14300735603568585, 0.1892966097004399] | False |
| [obqa_down_proj_band1_L18](Qwen3-4B/obqa_down_proj_band1_L18/explanation.md) | 2 | 0.129 | 0.157 | [0.12860045628312095, 0.19012544467093861] | True |
| [obqa_down_proj_band2_L30](Qwen3-4B/obqa_down_proj_band2_L30/explanation.md) | 3 | 0.136 | 0.088 | [0.10634958749866777, 0.16480351513811295] | False |
| [piqa_up_proj_band0_L1](Qwen3-4B/piqa_up_proj_band0_L1/explanation.md) | 3 | 0.084 | 0.189 | [0.12720696722810235, 0.24451070952153506] | False |
| [piqa_up_proj_band1_L13](Qwen3-4B/piqa_up_proj_band1_L13/explanation.md) | 2 | 0.140 | 0.183 | [0.14073320386728236, 0.22241498932010928] | False |
| [piqa_up_proj_band2_L33](Qwen3-4B/piqa_up_proj_band2_L33/explanation.md) | 2 | 0.147 | 0.116 | [0.13273563327681256, 0.1624688882754629] | True |
| [piqa_down_proj_band0_L7](Qwen3-4B/piqa_down_proj_band0_L7/explanation.md) | 4 | 1.766 | 0.559 | [1.6444408214424406, 1.8923110569907062] | False |
| [piqa_down_proj_band1_L23](Qwen3-4B/piqa_down_proj_band1_L23/explanation.md) | 4 | 0.237 | 0.304 | [0.2649486848065789, 0.361200213447676] | False |
| [piqa_down_proj_band2_L24](Qwen3-4B/piqa_down_proj_band2_L24/explanation.md) | 4 | 0.204 | 0.211 | [0.17702751444858197, 0.26129466645515426] | False |
| [siqa_up_proj_band0_L7](Qwen3-4B/siqa_up_proj_band0_L7/explanation.md) | 4 | 0.965 | 0.381 | [0.8849247960026646, 1.057464398915345] | False |
| [siqa_up_proj_band1_L23](Qwen3-4B/siqa_up_proj_band1_L23/explanation.md) | 4 | 0.112 | 0.116 | [0.09758403093475006, 0.13596974112660537] | False |
| [siqa_up_proj_band2_L25](Qwen3-4B/siqa_up_proj_band2_L25/explanation.md) | 4 | 0.185 | 0.176 | [0.1721238089429593, 0.1989789769495465] | False |
| [siqa_down_proj_band0_L2](Qwen3-4B/siqa_down_proj_band0_L2/explanation.md) | 4 | 0.396 | 0.535 | [0.40460014937237887, 0.681579197974367] | False |
| [siqa_down_proj_band1_L16](Qwen3-4B/siqa_down_proj_band1_L16/explanation.md) | 1 | 0.229 | 0.261 | [0.20752262831636295, 0.307743939039165] | False |
| [siqa_down_proj_band2_L35](Qwen3-4B/siqa_down_proj_band2_L35/explanation.md) | 3 | 0.118 | 0.155 | [0.11820316178742235, 0.18898435058897647] | False |
| [winogrande_up_proj_band0_L7](Qwen3-4B/winogrande_up_proj_band0_L7/explanation.md) | 3 | 0.153 | 0.091 | [0.14385375467629896, 0.16296739958802206] | False |
| [winogrande_up_proj_band1_L16](Qwen3-4B/winogrande_up_proj_band1_L16/explanation.md) | 3 | 0.195 | 0.172 | [0.16721684039858903, 0.22145946514000922] | False |
| [winogrande_up_proj_band2_L34](Qwen3-4B/winogrande_up_proj_band2_L34/explanation.md) | 1 | 0.172 | 0.164 | [0.15031784253748792, 0.19408878068054053] | False |
| [winogrande_down_proj_band0_L2](Qwen3-4B/winogrande_down_proj_band0_L2/explanation.md) | 4 | 0.104 | 0.285 | [0.22282021527769835, 0.36212595259848246] | False |
| [winogrande_down_proj_band1_L23](Qwen3-4B/winogrande_down_proj_band1_L23/explanation.md) | 4 | 0.144 | 0.212 | [0.17340242466699568, 0.25090745445220103] | False |
| [winogrande_down_proj_band2_L35](Qwen3-4B/winogrande_down_proj_band2_L35/explanation.md) | 1 | 0.127 | 0.134 | [0.11809332862129036, 0.15267516867265807] | False |
| [hellaswag_up_proj_band0_L7](Qwen3-4B/hellaswag_up_proj_band0_L7/explanation.md) | 4 | 0.231 | 0.115 | [0.17376221462934907, 0.2928093614886539] | False |
| [hellaswag_up_proj_band1_L17](Qwen3-4B/hellaswag_up_proj_band1_L17/explanation.md) | 4 | 0.217 | 0.195 | [0.14360541506709376, 0.31387030825381546] | False |
| [hellaswag_up_proj_band2_L35](Qwen3-4B/hellaswag_up_proj_band2_L35/explanation.md) | 4 | 0.031 | 0.095 | [0.07737382774142394, 0.11484341323535659] | True |
| [hellaswag_down_proj_band0_L2](Qwen3-4B/hellaswag_down_proj_band0_L2/explanation.md) | 4 | 0.255 | 0.351 | [0.26783063762945664, 0.5316305267951237] | False |
| [hellaswag_down_proj_band1_L17](Qwen3-4B/hellaswag_down_proj_band1_L17/explanation.md) | 4 | 0.330 | 0.287 | [0.27290125785017516, 0.40059098619270844] | False |
| [hellaswag_down_proj_band2_L24](Qwen3-4B/hellaswag_down_proj_band2_L24/explanation.md) | 4 | 0.364 | 0.286 | [0.31453486041035833, 0.4206234054452844] | False |

### Qwen3-8B

Status: `{'state': 'complete', 'motifs': 48}`

Completed 48 motifs. Held-out local sufficiency + necessity: **21/48**. At least two directions + exhaustive minimality + reduced monitored collateral: **4/48**. These are exploratory, scope-limited counts.

Fixed-group held-out equivalence counts at tolerances 0.10 / 0.20 / 0.30: `{'0.1': 3, '0.2': 21, '0.3': 30}`. Groups are not reselected on test.

![Sufficiency, necessity and minimality](Qwen3-8B/sufficiency_necessity_minimality.png)

![Equal-size paired controls](Qwen3-8B/equal_size_paired_comparisons.png)

![Actual output-level validation](Qwen3-8B/output_sufficiency_necessity.png)

[All metrics](Qwen3-8B/metrics.csv) · [Exact subset audits](Qwen3-8B/summary.json)

| Motif | Selected size | S error | N error | Joint 95% interval | Multi-direction minimal-specific evidence |
|---|---:|---:|---:|---|---|
| [arcc_up_proj_band0_L3](Qwen3-8B/arcc_up_proj_band0_L3/explanation.md) | 4 | 0.618 | 1.029 | [0.8326118012856181, 1.4152679096395417] | False |
| [arcc_up_proj_band1_L18](Qwen3-8B/arcc_up_proj_band1_L18/explanation.md) | 3 | 0.169 | 0.200 | [0.18296717030715723, 0.2154561548602709] | False |
| [arcc_up_proj_band2_L35](Qwen3-8B/arcc_up_proj_band2_L35/explanation.md) | 2 | 0.110 | 0.143 | [0.12429376192942286, 0.1600739831405948] | False |
| [arcc_down_proj_band0_L1](Qwen3-8B/arcc_down_proj_band0_L1/explanation.md) | 4 | 0.026 | 0.250 | [0.2070733152429149, 0.3090708498752487] | False |
| [arcc_down_proj_band1_L22](Qwen3-8B/arcc_down_proj_band1_L22/explanation.md) | 4 | 0.566 | 0.463 | [0.4232888270707618, 0.7620884221323483] | False |
| [arcc_down_proj_band2_L31](Qwen3-8B/arcc_down_proj_band2_L31/explanation.md) | 4 | 0.112 | 0.083 | [0.06855034406169423, 0.1603075482356408] | False |
| [arce_up_proj_band0_L7](Qwen3-8B/arce_up_proj_band0_L7/explanation.md) | 4 | 0.047 | 0.050 | [0.04523706358520705, 0.06345242574615509] | False |
| [arce_up_proj_band1_L16](Qwen3-8B/arce_up_proj_band1_L16/explanation.md) | 4 | 0.072 | 0.087 | [0.06122131615137642, 0.11094607392609084] | False |
| [arce_up_proj_band2_L35](Qwen3-8B/arce_up_proj_band2_L35/explanation.md) | 2 | 0.143 | 0.116 | [0.13353126293499742, 0.15188044614432145] | True |
| [arce_down_proj_band0_L1](Qwen3-8B/arce_down_proj_band0_L1/explanation.md) | 4 | 0.006 | 0.231 | [0.19665551208070128, 0.2653278954925101] | False |
| [arce_down_proj_band1_L15](Qwen3-8B/arce_down_proj_band1_L15/explanation.md) | 3 | 0.169 | 0.109 | [0.14696733235793707, 0.19154168845071792] | True |
| [arce_down_proj_band2_L31](Qwen3-8B/arce_down_proj_band2_L31/explanation.md) | 3 | 0.195 | 0.171 | [0.17808556209157542, 0.21370404510930802] | False |
| [boolq_up_proj_band0_L7](Qwen3-8B/boolq_up_proj_band0_L7/explanation.md) | 4 | 0.394 | 0.212 | [0.36251541760062195, 0.4310893687088155] | False |
| [boolq_up_proj_band1_L12](Qwen3-8B/boolq_up_proj_band1_L12/explanation.md) | 4 | 0.335 | 0.400 | [0.31187397825185204, 0.5326095536700544] | False |
| [boolq_up_proj_band2_L24](Qwen3-8B/boolq_up_proj_band2_L24/explanation.md) | 4 | 0.230 | 0.250 | [0.2125993958248636, 0.3007004637060765] | False |
| [boolq_down_proj_band0_L2](Qwen3-8B/boolq_down_proj_band0_L2/explanation.md) | 4 | 0.046 | 0.164 | [0.1537711127237961, 0.17373975355404625] | False |
| [boolq_down_proj_band1_L17](Qwen3-8B/boolq_down_proj_band1_L17/explanation.md) | 4 | 0.489 | 0.493 | [0.4419984078093048, 0.5411456759806363] | False |
| [boolq_down_proj_band2_L35](Qwen3-8B/boolq_down_proj_band2_L35/explanation.md) | 3 | 0.142 | 0.163 | [0.1394986891509965, 0.1904503093506405] | True |
| [obqa_up_proj_band0_L3](Qwen3-8B/obqa_up_proj_band0_L3/explanation.md) | 4 | 0.371 | 0.713 | [0.6424017987506631, 0.7838497715382703] | False |
| [obqa_up_proj_band1_L20](Qwen3-8B/obqa_up_proj_band1_L20/explanation.md) | 4 | 0.226 | 0.262 | [0.20599022698568678, 0.32886400661231646] | False |
| [obqa_up_proj_band2_L35](Qwen3-8B/obqa_up_proj_band2_L35/explanation.md) | 3 | 0.141 | 0.147 | [0.12202572967072249, 0.20050394975045013] | False |
| [obqa_down_proj_band0_L3](Qwen3-8B/obqa_down_proj_band0_L3/explanation.md) | 4 | 0.176 | 0.705 | [0.6072655184649323, 0.8070422662666458] | False |
| [obqa_down_proj_band1_L19](Qwen3-8B/obqa_down_proj_band1_L19/explanation.md) | 2 | 0.121 | 0.118 | [0.09044669413615254, 0.1551110841519154] | False |
| [obqa_down_proj_band2_L35](Qwen3-8B/obqa_down_proj_band2_L35/explanation.md) | 3 | 0.102 | 0.085 | [0.08505337489692702, 0.12829657952698212] | False |
| [piqa_up_proj_band0_L3](Qwen3-8B/piqa_up_proj_band0_L3/explanation.md) | 4 | 0.150 | 0.181 | [0.14680992658070446, 0.2179910575888315] | False |
| [piqa_up_proj_band1_L17](Qwen3-8B/piqa_up_proj_band1_L17/explanation.md) | 4 | 0.310 | 0.348 | [0.27098324738384494, 0.45005990806048435] | False |
| [piqa_up_proj_band2_L24](Qwen3-8B/piqa_up_proj_band2_L24/explanation.md) | 4 | 0.147 | 0.164 | [0.12525276111521394, 0.2060322271206658] | False |
| [piqa_down_proj_band0_L2](Qwen3-8B/piqa_down_proj_band0_L2/explanation.md) | 3 | 0.027 | 0.189 | [0.15947273678121346, 0.21995673749668515] | False |
| [piqa_down_proj_band1_L20](Qwen3-8B/piqa_down_proj_band1_L20/explanation.md) | 3 | 0.131 | 0.129 | [0.11007110347374076, 0.15843441673301606] | False |
| [piqa_down_proj_band2_L31](Qwen3-8B/piqa_down_proj_band2_L31/explanation.md) | 4 | 1.745 | 1.098 | [1.3692165015785098, 2.1995844439987793] | False |
| [siqa_up_proj_band0_L3](Qwen3-8B/siqa_up_proj_band0_L3/explanation.md) | 4 | 0.186 | 0.888 | [0.669793760574917, 1.0565885335743173] | False |
| [siqa_up_proj_band1_L16](Qwen3-8B/siqa_up_proj_band1_L16/explanation.md) | 4 | 0.132 | 0.164 | [0.13560421596059624, 0.19862481175968785] | False |
| [siqa_up_proj_band2_L34](Qwen3-8B/siqa_up_proj_band2_L34/explanation.md) | 3 | 0.134 | 0.097 | [0.11340941998963686, 0.15656413702918678] | False |
| [siqa_down_proj_band0_L2](Qwen3-8B/siqa_down_proj_band0_L2/explanation.md) | 3 | 0.147 | 0.149 | [0.13869199547917355, 0.16777276454711296] | False |
| [siqa_down_proj_band1_L19](Qwen3-8B/siqa_down_proj_band1_L19/explanation.md) | 4 | 0.102 | 0.095 | [0.08304412610586237, 0.1189003968580363] | True |
| [siqa_down_proj_band2_L35](Qwen3-8B/siqa_down_proj_band2_L35/explanation.md) | 4 | 0.049 | 0.129 | [0.0947147285054467, 0.17114912707869515] | False |
| [winogrande_up_proj_band0_L7](Qwen3-8B/winogrande_up_proj_band0_L7/explanation.md) | 4 | 0.394 | 0.158 | [0.3549640451618134, 0.45208491082033925] | False |
| [winogrande_up_proj_band1_L17](Qwen3-8B/winogrande_up_proj_band1_L17/explanation.md) | 4 | 0.476 | 0.615 | [0.48522214713406714, 0.7580509800228337] | False |
| [winogrande_up_proj_band2_L35](Qwen3-8B/winogrande_up_proj_band2_L35/explanation.md) | 3 | 0.067 | 0.044 | [0.055688893694173694, 0.07756042527058674] | False |
| [winogrande_down_proj_band0_L2](Qwen3-8B/winogrande_down_proj_band0_L2/explanation.md) | 4 | 0.019 | 0.217 | [0.1474799470602465, 0.27103799632650166] | False |
| [winogrande_down_proj_band1_L23](Qwen3-8B/winogrande_down_proj_band1_L23/explanation.md) | 4 | 0.310 | 0.292 | [0.26122588991846296, 0.3694522146787264] | False |
| [winogrande_down_proj_band2_L35](Qwen3-8B/winogrande_down_proj_band2_L35/explanation.md) | 4 | 0.019 | 0.064 | [0.0516766763092724, 0.07499747834189036] | False |
| [hellaswag_up_proj_band0_L3](Qwen3-8B/hellaswag_up_proj_band0_L3/explanation.md) | 4 | 1.143 | 0.931 | [1.0391626175930457, 1.2432318744937136] | False |
| [hellaswag_up_proj_band1_L18](Qwen3-8B/hellaswag_up_proj_band1_L18/explanation.md) | 3 | 0.114 | 0.121 | [0.1016585064531429, 0.14179767642932825] | False |
| [hellaswag_up_proj_band2_L35](Qwen3-8B/hellaswag_up_proj_band2_L35/explanation.md) | 4 | 0.267 | 0.267 | [0.24706555332290658, 0.29136028994003466] | False |
| [hellaswag_down_proj_band0_L2](Qwen3-8B/hellaswag_down_proj_band0_L2/explanation.md) | 3 | 0.151 | 0.166 | [0.14049097878339473, 0.19353467590163276] | False |
| [hellaswag_down_proj_band1_L14](Qwen3-8B/hellaswag_down_proj_band1_L14/explanation.md) | 4 | 0.375 | 0.506 | [0.37139207212735637, 0.9249121375548409] | False |
| [hellaswag_down_proj_band2_L34](Qwen3-8B/hellaswag_down_proj_band2_L34/explanation.md) | 4 | 0.084 | 0.086 | [0.06925232091522986, 0.10979426481043784] | False |

### Qwen3-14B

Status: `{'state': 'measuring', 'motif': 44, 'total': 48, 'key': 'hellaswag_up_proj_band1_L21', 'subset': 64, 'subsets': 64}`

Completed 44 motifs. Held-out local sufficiency + necessity: **23/44**. At least two directions + exhaustive minimality + reduced monitored collateral: **6/44**. These are exploratory, scope-limited counts.

Fixed-group held-out equivalence counts at tolerances 0.10 / 0.20 / 0.30: `{'0.1': 5, '0.2': 23, '0.3': 31}`. Groups are not reselected on test.

![Sufficiency, necessity and minimality](Qwen3-14B/sufficiency_necessity_minimality.png)

![Equal-size paired controls](Qwen3-14B/equal_size_paired_comparisons.png)

![Actual output-level validation](Qwen3-14B/output_sufficiency_necessity.png)

[All metrics](Qwen3-14B/metrics.csv) · [Exact subset audits](Qwen3-14B/summary.json)

| Motif | Selected size | S error | N error | Joint 95% interval | Multi-direction minimal-specific evidence |
|---|---:|---:|---:|---|---|
| [arcc_up_proj_band0_L7](Qwen3-14B/arcc_up_proj_band0_L7/explanation.md) | 4 | 0.603 | 1.554 | [1.4086752336344548, 1.7123531522331377] | False |
| [arcc_up_proj_band1_L19](Qwen3-14B/arcc_up_proj_band1_L19/explanation.md) | 4 | 0.118 | 0.135 | [0.10644759981842795, 0.15730677792426237] | True |
| [arcc_up_proj_band2_L31](Qwen3-14B/arcc_up_proj_band2_L31/explanation.md) | 4 | 0.084 | 0.058 | [0.06300537354806356, 0.10928100142727946] | True |
| [arcc_down_proj_band0_L2](Qwen3-14B/arcc_down_proj_band0_L2/explanation.md) | 3 | 0.065 | 0.088 | [0.07116508291466671, 0.10716567788632088] | False |
| [arcc_down_proj_band1_L17](Qwen3-14B/arcc_down_proj_band1_L17/explanation.md) | 2 | 0.183 | 0.175 | [0.16666284461756303, 0.20177116686959579] | False |
| [arcc_down_proj_band2_L39](Qwen3-14B/arcc_down_proj_band2_L39/explanation.md) | 1 | 0.204 | 0.142 | [0.18796661529737188, 0.22098701040180385] | False |
| [arce_up_proj_band0_L2](Qwen3-14B/arce_up_proj_band0_L2/explanation.md) | 3 | 0.042 | 0.123 | [0.09522256282939894, 0.15681968843120606] | False |
| [arce_up_proj_band1_L20](Qwen3-14B/arce_up_proj_band1_L20/explanation.md) | 4 | 0.476 | 0.694 | [0.5780163782857892, 0.8368225280779983] | False |
| [arce_up_proj_band2_L38](Qwen3-14B/arce_up_proj_band2_L38/explanation.md) | 3 | 0.155 | 0.146 | [0.1351754633256356, 0.1775890609160716] | False |
| [arce_down_proj_band0_L2](Qwen3-14B/arce_down_proj_band0_L2/explanation.md) | 2 | 0.168 | 0.186 | [0.1622972800680323, 0.2288620038452565] | False |
| [arce_down_proj_band1_L20](Qwen3-14B/arce_down_proj_band1_L20/explanation.md) | 4 | 0.441 | 0.605 | [0.5187532535550085, 0.7101591069432583] | False |
| [arce_down_proj_band2_L39](Qwen3-14B/arce_down_proj_band2_L39/explanation.md) | 4 | 0.056 | 0.029 | [0.04672564870406877, 0.066212550905855] | False |
| [boolq_up_proj_band0_L7](Qwen3-14B/boolq_up_proj_band0_L7/explanation.md) | 4 | 0.576 | 0.636 | [0.586722919273607, 0.6958566266043738] | False |
| [boolq_up_proj_band1_L19](Qwen3-14B/boolq_up_proj_band1_L19/explanation.md) | 4 | 0.046 | 0.060 | [0.047956162075702365, 0.0722145947089225] | False |
| [boolq_up_proj_band2_L38](Qwen3-14B/boolq_up_proj_band2_L38/explanation.md) | 4 | 0.124 | 0.134 | [0.10695789893717086, 0.16985111965340915] | True |
| [boolq_down_proj_band0_L2](Qwen3-14B/boolq_down_proj_band0_L2/explanation.md) | 4 | 0.051 | 0.191 | [0.16916179346554938, 0.22038057827499555] | False |
| [boolq_down_proj_band1_L18](Qwen3-14B/boolq_down_proj_band1_L18/explanation.md) | 2 | 0.100 | 0.108 | [0.08999074501650384, 0.1280958522453427] | False |
| [boolq_down_proj_band2_L38](Qwen3-14B/boolq_down_proj_band2_L38/explanation.md) | 4 | 0.137 | 0.150 | [0.11440948713008835, 0.19832763717969557] | False |
| [obqa_up_proj_band0_L7](Qwen3-14B/obqa_up_proj_band0_L7/explanation.md) | 4 | 0.079 | 0.086 | [0.07855206685203844, 0.09479237666250535] | False |
| [obqa_up_proj_band1_L20](Qwen3-14B/obqa_up_proj_band1_L20/explanation.md) | 1 | 0.172 | 0.176 | [0.15000407459429047, 0.2089631547562846] | False |
| [obqa_up_proj_band2_L39](Qwen3-14B/obqa_up_proj_band2_L39/explanation.md) | 2 | 0.172 | 0.152 | [0.1625362489329502, 0.18201564686068988] | False |
| [obqa_down_proj_band0_L2](Qwen3-14B/obqa_down_proj_band0_L2/explanation.md) | 1 | 0.099 | 0.107 | [0.0941069627681959, 0.1331566597801942] | False |
| [obqa_down_proj_band1_L23](Qwen3-14B/obqa_down_proj_band1_L23/explanation.md) | 4 | 0.696 | 0.649 | [0.5847248400131209, 0.8218617467713021] | False |
| [obqa_down_proj_band2_L39](Qwen3-14B/obqa_down_proj_band2_L39/explanation.md) | 3 | 0.159 | 0.089 | [0.14942418659939768, 0.16693754998488258] | True |
| [piqa_up_proj_band0_L7](Qwen3-14B/piqa_up_proj_band0_L7/explanation.md) | 4 | 0.094 | 0.669 | [0.6184131446222788, 0.7343808989192898] | False |
| [piqa_up_proj_band1_L20](Qwen3-14B/piqa_up_proj_band1_L20/explanation.md) | 4 | 0.339 | 0.357 | [0.28502764672659214, 0.4480811055648927] | False |
| [piqa_up_proj_band2_L27](Qwen3-14B/piqa_up_proj_band2_L27/explanation.md) | 4 | 0.133 | 0.119 | [0.08801399419684836, 0.1769405243480082] | False |
| [piqa_down_proj_band0_L2](Qwen3-14B/piqa_down_proj_band0_L2/explanation.md) | 3 | 0.051 | 0.167 | [0.13013170043181027, 0.21301378411390576] | False |
| [piqa_down_proj_band1_L22](Qwen3-14B/piqa_down_proj_band1_L22/explanation.md) | 2 | 0.131 | 0.155 | [0.12679919644338306, 0.18277959852579753] | False |
| [piqa_down_proj_band2_L27](Qwen3-14B/piqa_down_proj_band2_L27/explanation.md) | 4 | 0.136 | 0.134 | [0.0968090040439918, 0.1761018469761758] | True |
| [siqa_up_proj_band0_L7](Qwen3-14B/siqa_up_proj_band0_L7/explanation.md) | 4 | 0.487 | 0.225 | [0.47789319913801165, 0.49818522001225624] | False |
| [siqa_up_proj_band1_L21](Qwen3-14B/siqa_up_proj_band1_L21/explanation.md) | 4 | 0.122 | 0.165 | [0.14895924023950877, 0.17937578282812347] | False |
| [siqa_up_proj_band2_L38](Qwen3-14B/siqa_up_proj_band2_L38/explanation.md) | 4 | 0.053 | 0.053 | [0.04483263165723216, 0.06627748867923766] | True |
| [siqa_down_proj_band0_L2](Qwen3-14B/siqa_down_proj_band0_L2/explanation.md) | 2 | 0.121 | 0.146 | [0.12816758770290831, 0.1690458525778782] | False |
| [siqa_down_proj_band1_L21](Qwen3-14B/siqa_down_proj_band1_L21/explanation.md) | 2 | 0.149 | 0.191 | [0.17775621242578582, 0.20464580292949336] | False |
| [siqa_down_proj_band2_L39](Qwen3-14B/siqa_down_proj_band2_L39/explanation.md) | 3 | 0.205 | 0.061 | [0.1884287663893318, 0.2204292741810919] | False |
| [winogrande_up_proj_band0_L7](Qwen3-14B/winogrande_up_proj_band0_L7/explanation.md) | 4 | 0.539 | 0.089 | [0.514460091971577, 0.5634317590671755] | False |
| [winogrande_up_proj_band1_L20](Qwen3-14B/winogrande_up_proj_band1_L20/explanation.md) | 4 | 0.367 | 0.175 | [0.3152715202823216, 0.4322957182012786] | False |
| [winogrande_up_proj_band2_L37](Qwen3-14B/winogrande_up_proj_band2_L37/explanation.md) | 2 | 0.098 | 0.172 | [0.1602649272247212, 0.18456269626886002] | False |
| [winogrande_down_proj_band0_L2](Qwen3-14B/winogrande_down_proj_band0_L2/explanation.md) | 3 | 0.086 | 0.073 | [0.08100629893841427, 0.09549430017260799] | False |
| [winogrande_down_proj_band1_L18](Qwen3-14B/winogrande_down_proj_band1_L18/explanation.md) | 4 | 0.436 | 0.412 | [0.38743381446682884, 0.48788167561322454] | False |
| [winogrande_down_proj_band2_L37](Qwen3-14B/winogrande_down_proj_band2_L37/explanation.md) | 2 | 0.098 | 0.172 | [0.16030315144028706, 0.18458566322799042] | False |
| [hellaswag_up_proj_band0_L7](Qwen3-14B/hellaswag_up_proj_band0_L7/explanation.md) | 4 | 0.458 | 0.713 | [0.6312539008605735, 0.8068317141126469] | False |
| [hellaswag_up_proj_band1_L21](Qwen3-14B/hellaswag_up_proj_band1_L21/explanation.md) | 4 | 0.341 | 0.343 | [0.24504853197494755, 0.5217018512606368] | False |

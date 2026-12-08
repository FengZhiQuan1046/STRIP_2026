# Local dependency mechanism

Motif: `obqa_up_proj_band2_L35`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (34, 'up_proj', 0) | 194.316 | 183.232 |
| 1 | (34, 'down_proj', 2) | 21.6566 | 36.8076 |
| 2 | (34, 'up_proj', 13) | 17.7179 | 17.4268 |
| 3 | (34, 'down_proj', 0) | 333.893 | 293.642 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (35, 'up_proj', 4)

`predicted normalized change = +0.362214 (m_0 L_0) +0.0679502 (m_1) +0.0831012 (m_0 m_1 L_0 L_1) +0.352939 (m_0) +0.0826287 (m_0 m_1 C_0 C_1) -0.0573661 (m_1 L_1) +0.327496 (m_0 C_0) -0.0254223 (m_0 m_1)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 10)

`predicted normalized change = +1.38226 (m_0 C_0) +0.693987 (m_3 L_3) +0.43236 (m_2 C_2) +0.256861 (m_0 m_3 L_0 L_3) +0.346454 (m_0 m_2 C_0 C_2) +0.05456 (m_2 m_3) +1.38834 (m_0) -0.0915056 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 2)

`predicted normalized change = -0.741616 (m_0 L_0) -0.20107 (m_2 L_2) +0.236054 (m_0 m_3) +0.0717943 (m_1 L_1) -0.131661 (m_0 m_1 C_0 C_1) -0.0595168 (m_3 L_3) -0.0533813 (m_1 m_3 C_1 C_3) +0.0320881 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0954861 (m_0 m_2 L_0 L_2) -0.0653717 (m_0 L_0) +0.0476966 (m_0 m_3) -0.0248766 (m_0 m_1 C_0 C_1) -0.0151507 (m_2 m_3 L_2 L_3) +0.0701331 (m_0 m_2 C_0 C_2) -0.00665722 (m_1) +0.0231756 (m_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
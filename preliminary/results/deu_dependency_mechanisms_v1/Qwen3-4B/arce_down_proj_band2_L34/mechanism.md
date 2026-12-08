# Local dependency mechanism

Motif: `arce_down_proj_band2_L34`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (33, 'down_proj', 0) | 40.8423 | 38.1262 |
| 1 | (33, 'up_proj', 0) | 73.473 | 80.4083 |
| 2 | (33, 'up_proj', 2) | 21.8332 | 26.6851 |
| 3 | (33, 'up_proj', 9) | 14.2605 | 10.496 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (34, 'down_proj', 1)

`predicted normalized change = -0.589966 (m_1) +0.96112 (m_0 L_0) -0.506897 (m_2 L_2) -0.397542 (m_3 C_3) +0.0727243 (m_0 m_3) -0.168305 (m_1 m_2) -0.147824 (m_0 m_1) -0.107444 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (34, 'down_proj', 2556)

`predicted normalized change = +2.38712 (m_1 L_1) -0.169943 (m_2 C_2) +0.115475 (m_0 L_0) +0.11535 (m_1 m_2) -0.124915 (m_0 m_2) -0.0743536 (m_0 m_1 C_0 C_1) -1.13489 (m_1) +0.0409864 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (34, 'up_proj', 8)

`predicted normalized change = -0.332128 (m_1 L_1) +0.126437 (m_0) -0.0792186 (m_3 L_3) -0.0507882 (m_0 m_1 L_0 L_1) +0.0273507 (m_0 m_3) +0.0755798 (m_0 L_0) -0.00575162 (m_1 m_3) -0.0325028 (m_3 C_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.115397 (m_1 L_1) +0.0183658 (m_0 L_0) -0.0204851 (m_3 C_3) -0.0430827 (m_1 m_2 C_1 C_2) +0.0169837 (m_2) -0.100955 (m_1 m_3 C_1 C_3) -0.00515063 (m_0 m_1 C_0 C_1) +0.0926528 (m_1 m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
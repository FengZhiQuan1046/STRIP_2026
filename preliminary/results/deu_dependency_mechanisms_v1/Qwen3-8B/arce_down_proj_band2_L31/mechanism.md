# Local dependency mechanism

Motif: `arce_down_proj_band2_L31`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (30, 'up_proj', 0) | 49.8654 | 56.7085 |
| 1 | (30, 'down_proj', 0) | 31.3403 | 34.779 |
| 2 | (30, 'down_proj', 1) | 57.0497 | 59.6592 |
| 3 | (30, 'up_proj', 1) | 29.279 | 28.6985 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (31, 'down_proj', 4089)

`predicted normalized change = -0.466701 (m_0 L_0) +0.452979 (m_1 L_1) +0.303501 (m_2 L_2) -0.222681 (m_0 m_1 L_0 L_1) -0.0654575 (m_3 L_3) -0.164867 (m_0 m_2) -0.0913562 (m_1 m_3 C_1 C_3) -0.0768861 (m_2 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (31, 'up_proj', 8)

`predicted normalized change = -0.261275 (m_0 L_0) +0.171954 (m_2 L_2) +0.119954 (m_3 L_3) -0.12688 (m_0 m_2) -0.0331456 (m_2 m_3 L_2 L_3) -0.0125734 (m_0 m_3 L_0 L_3) +0.114387 (m_2) -0.0342289 (m_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (31, 'down_proj', 3907)

`predicted normalized change = -0.359947 (m_0 L_0) +0.0350432 (m_2 m_3 L_2 L_3) +0.0584392 (m_3 C_3) -0.0804374 (m_1) +0.0920335 (m_2 L_2) -0.0922406 (m_0 m_2) +0.0339923 (m_0 m_1 L_0 L_1) -0.0313994 (m_1 m_3 C_1 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0171816 (m_1) +0.0171085 (m_2) -0.00597805 (m_3) -0.0231307 (m_0 m_2 C_0 C_2) +0.0245713 (m_0 m_1 C_0 C_1) +0.00255387 (m_1 m_2 L_1 L_2) -0.0196314 (m_0 m_1 L_0 L_1) +0.0153868 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
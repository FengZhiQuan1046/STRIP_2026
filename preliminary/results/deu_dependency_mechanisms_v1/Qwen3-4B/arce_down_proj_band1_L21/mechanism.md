# Local dependency mechanism

Motif: `arce_down_proj_band1_L21`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (20, 'down_proj', 4) | 2.11841 | 0.862917 |
| 1 | (20, 'up_proj', 6) | 6.67254 | 1.41769 |
| 2 | (20, 'down_proj', 5) | 1.88243 | 0.717981 |
| 3 | (20, 'up_proj', 22) | 5.01978 | 2.61 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (21, 'down_proj', 4)

`predicted normalized change = -0.482966 (m_0 L_0) +0.239955 (m_1) -0.11477 (m_2 C_2) -0.0350948 (m_1 C_1) -0.115707 (m_0 m_1 L_0 L_1) -0.0642959 (m_1 m_2 L_1 L_2) -0.0488748 (m_0 m_2 L_0 L_2) -0.0833103 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (21, 'down_proj', 0)

`predicted normalized change = +0.0736106 (m_0 m_2) +0.298857 (m_3 L_3) -0.308444 (m_2 L_2) +0.245644 (m_0) -0.0799911 (m_0 m_3 C_0 C_3) -0.0581684 (m_2 m_3 C_2 C_3) -0.114133 (m_0 m_2 C_0 C_2) +0.0640707 (m_2 C_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (21, 'down_proj', 9)

`predicted normalized change = +0.472764 (m_0 L_0) -0.201923 (m_2) -0.164001 (m_3 L_3) +0.0727824 (m_0 m_3 C_0 C_3) +0.0433574 (m_2 m_3 C_2 C_3) +0.0252984 (m_0 m_2 C_0 C_2) -0.0551359 (m_0 C_0) +0.0837783 (m_2 L_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0241178 (m_2) -0.00330913 (m_3 L_3) +0.00407588 (m_1) +0.000645456 (m_0 m_3) -0.00184603 (m_0 C_0) -0.00775404 (m_1 m_2) -0.003707 (m_0) +0.00116152 (m_3 C_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
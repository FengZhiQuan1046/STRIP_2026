# Local dependency mechanism

Motif: `arce_up_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 5) | 1.48634 | 50.7186 |
| 1 | (6, 'down_proj', 20) | 0.760686 | 51.7139 |
| 2 | (6, 'down_proj', 32) | 0.820264 | 27.7415 |
| 3 | (6, 'down_proj', 4) | 0.205439 | 30.7776 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'up_proj', 1)

`predicted normalized change = +2.25269 (m_0) -1.13666 (m_1) +0.85001 (m_3) -0.597865 (m_2 C_2) -0.442917 (m_0 m_1 L_0 L_1) -0.206955 (m_1 m_2 C_1 C_2) +0.199573 (m_2 m_3 C_2 C_3) +0.0843271 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (7, 'down_proj', 169)

`predicted normalized change = -0.87769 (m_1) -0.479285 (m_0) -0.414299 (m_3) +0.512296 (m_0 m_1) +0.376756 (m_0 m_3) +0.25664 (m_1 m_3) -0.036397 (m_3 L_3) -0.158485 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (7, 'down_proj', 73)

`predicted normalized change = -0.662348 (m_2) -0.0526552 (m_1 m_2) -0.286467 (m_1) +0.154728 (m_1 m_2 C_1 C_2) -0.138524 (m_1 C_1) -0.107566 (m_1 L_1) +0.0819214 (m_2 C_2) +0.0804597 (m_2 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.567544 (m_0) -0.483272 (m_1) -0.108802 (m_2 L_2) -0.0502643 (m_3 L_3) -0.193085 (m_0 m_1 L_0 L_1) -0.113205 (m_0 m_3) -0.0681653 (m_2 m_3 L_2 L_3) -0.0632355 (m_0 m_1 C_0 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
# Local dependency mechanism

Motif: `obqa_down_proj_band2_L39`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (38, 'up_proj', 0) | 254.974 | 267.947 |
| 1 | (38, 'down_proj', 0) | 270.508 | 357.699 |
| 2 | (38, 'down_proj', 3) | 91.3172 | 92.0439 |
| 3 | (38, 'up_proj', 2) | 31.7347 | 45.171 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (39, 'down_proj', 8)

`predicted normalized change = +1.90591 (m_0 L_0) -0.127382 (m_1 L_1) -0.0440484 (m_2 C_2) +0.153561 (m_0 m_1 C_0 C_1) -0.405304 (m_0 m_2 C_0 C_2) +0.0580476 (m_1 m_2 L_1 L_2) -0.713646 (m_0) +0.312557 (m_0 m_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (39, 'up_proj', 6)

`predicted normalized change = +0.25002 (m_0 C_0) +0.190512 (m_2 L_2) +0.093756 (m_3 L_3) +0.0541996 (m_0 m_3 L_0 L_3) +0.243422 (m_0) +0.0216572 (m_0 m_2 C_0 C_2) +0.0338292 (m_2 m_3) +0.229347 (m_0 L_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (39, 'down_proj', 4)

`predicted normalized change = +0.35311 (m_0 C_0) +0.155297 (m_1 L_1) -0.0934346 (m_3 L_3) +0.0901104 (m_2 L_2) -0.152025 (m_0 m_1 C_0 C_1) +0.0792048 (m_0 m_3 C_0 C_3) -0.0330263 (m_0 m_3 L_0 L_3) +0.0160617 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.212058 (m_0 L_0) +0.0816227 (m_1 L_1) +0.0532519 (m_2) -0.315147 (m_0 m_3 L_0 L_3) +0.00161851 (m_3 C_3) +0.295503 (m_0 m_3 C_0 C_3) -0.0564518 (m_0 m_1 C_0 C_1) -0.043474 (m_1 m_3 L_1 L_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
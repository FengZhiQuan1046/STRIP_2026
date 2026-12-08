# Local dependency mechanism

Motif: `hellaswag_up_proj_band1_L21`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (20, 'down_proj', 0) | 12.8597 | 10.2843 |
| 1 | (20, 'up_proj', 15) | 7.36668 | 2.5188 |
| 2 | (20, 'down_proj', 9) | 1.18803 | 0.469726 |
| 3 | (20, 'up_proj', 0) | 8.56576 | 8.6114 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (21, 'up_proj', 10)

`predicted normalized change = +0.284523 (m_0 C_0) +0.419461 (m_1 L_1) +0.306506 (m_2 L_2) -0.156015 (m_3 L_3) +0.131956 (m_0 m_3) +0.0901996 (m_2 m_3 C_2 C_3) +0.421632 (m_0 L_0) -0.0559518 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (21, 'up_proj', 3)

`predicted normalized change = +0.69143 (m_0 L_0) +0.106614 (m_1) +0.307294 (m_0) -0.0808522 (m_0 m_1 C_0 C_1) +0.130526 (m_0 C_0) -0.184367 (m_1 L_1) +0.0413531 (m_0 m_1) -0.00498726 (m_1 C_1)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (21, 'up_proj', 2)

`predicted normalized change = +0.443494 (m_1 L_1) +0.1617 (m_3 L_3) +0.107781 (m_1 m_3) +0.239181 (m_1) +0.0455332 (m_3 C_3) +0.0172987 (m_1 C_1) -0.0335197 (m_1 m_3 C_1 C_3) +0.028542 (m_1 m_3 L_1 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0214714 (m_1) +0.014204 (m_3 L_3) -0.0306323 (m_0 m_2 L_0 L_2) -0.0151636 (m_0 m_2) +0.0174181 (m_2 m_3 C_2 C_3) +0.0254394 (m_0 m_1 L_0 L_1) -0.0270393 (m_0 m_1) +0.0111697 (m_0 C_0)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
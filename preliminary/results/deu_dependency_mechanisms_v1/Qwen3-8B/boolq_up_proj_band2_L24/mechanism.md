# Local dependency mechanism

Motif: `boolq_up_proj_band2_L24`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (23, 'down_proj', 6) | 3.15508 | 0.815168 |
| 1 | (23, 'down_proj', 0) | 12.9252 | 18.9484 |
| 2 | (23, 'up_proj', 1) | 21.4199 | 23.8795 |
| 3 | (23, 'up_proj', 4) | 17.8882 | 3.63264 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (24, 'up_proj', 3)

`predicted normalized change = -0.354687 (m_0 L_0) -0.00629278 (m_1 m_2 L_1 L_2) +0.286418 (m_3 L_3) -0.28546 (m_1 L_1) -0.263809 (m_2 C_2) -0.152554 (m_1 m_3) -0.107931 (m_0 m_2) -0.023761 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (24, 'up_proj', 9)

`predicted normalized change = -0.272096 (m_0 L_0) +0.156233 (m_1 L_1) +0.0555865 (m_0 m_1 L_0 L_1) -0.0117306 (m_0 C_0) -0.0214021 (m_0 m_1 C_0 C_1) -0.098905 (m_1) +0.000334487 (m_0) -0.109908 (m_1 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (24, 'up_proj', 0)

`predicted normalized change = +0.304986 (m_2 L_2) -0.156047 (m_3) -0.168225 (m_1 L_1) -0.0768945 (m_1 m_3 L_1 L_3) -0.0221489 (m_1 m_2) -0.039316 (m_2 m_3) -0.0491138 (m_2) +0.0280566 (m_2 m_3 C_2 C_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.031993 (m_3 C_3) -0.0174139 (m_2) -0.0256471 (m_0 m_3 C_0 C_3) +0.00769936 (m_0 C_0) +0.00498556 (m_0 L_0) +0.0150581 (m_0 m_2 L_0 L_2) +0.0155842 (m_0 m_3) -7.69055e-05 (m_1 L_1)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
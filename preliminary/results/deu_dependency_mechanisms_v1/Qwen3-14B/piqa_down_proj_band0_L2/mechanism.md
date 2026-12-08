# Local dependency mechanism

Motif: `piqa_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 4.19809 | 4.56475 |
| 1 | (1, 'up_proj', 1) | 19.2226 | 10.8815 |
| 2 | (1, 'up_proj', 15) | 8.17551 | 5.93481 |
| 3 | (1, 'up_proj', 8) | 17.5886 | 16.5351 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 3)

`predicted normalized change = -12.8003 (m_0 L_0) +8.11717 (m_0 m_1) -0.91083 (m_1 C_1) -2.30631 (m_0) +0.478636 (m_2 L_2) +6.51499 (m_0 m_2 L_0 L_2) +4.27449 (m_0 m_2) -1.05234 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 8)

`predicted normalized change = +38.1003 (m_0 L_0) -7.21783 (m_0 m_1) -0.919585 (m_3 C_3) -0.824267 (m_1 m_2 C_1 C_2) -4.27605 (m_0 m_3 L_0 L_3) -3.11695 (m_0 m_2 L_0 L_2) -23.7442 (m_0) +0.827674 (m_1 C_1)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (2, 'down_proj', 5)

`predicted normalized change = -6.16649 (m_0 L_0) +4.63964 (m_0 m_3 L_0 L_3) +4.11433 (m_0 m_2 L_0 L_2) +0.707933 (m_2 C_2) +0.63489 (m_3 C_3) -1.20865 (m_0) +0.388816 (m_0 m_2) -0.22837 (m_0 m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.668885 (m_0) +0.768331 (m_0 m_2 L_0 L_2) +0.0140099 (m_1 C_1) +0.0795487 (m_0 m_1 L_0 L_1) +0.0273432 (m_2 m_3) -0.665538 (m_0 m_2 C_0 C_2) -0.0310409 (m_1 m_3 L_1 L_3) +0.471873 (m_0 C_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
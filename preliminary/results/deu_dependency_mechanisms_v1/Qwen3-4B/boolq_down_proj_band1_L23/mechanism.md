# Local dependency mechanism

Motif: `boolq_down_proj_band1_L23`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (22, 'up_proj', 0) | 14.5392 | 17.7121 |
| 1 | (22, 'up_proj', 9) | 12.0316 | 3.73163 |
| 2 | (22, 'up_proj', 5) | 11.9568 | 2.83654 |
| 3 | (22, 'down_proj', 1) | 1.98432 | 0.188022 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (23, 'down_proj', 5)

`predicted normalized change = +0.21792 (m_0 L_0) +0.158066 (m_2 L_2) -0.0862331 (m_1 L_1) +0.0344763 (m_1 m_2) -0.082651 (m_1 m_2 C_1 C_2) +0.118468 (m_0 m_1) +0.165748 (m_0 m_2) -0.0782136 (m_1 C_1)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target (23, 'down_proj', 2)

`predicted normalized change = -0.169544 (m_3 L_3) -0.230186 (m_1 L_1) -0.121709 (m_2 L_2) -0.0484234 (m_1 m_3 L_1 L_3) +0.00704699 (m_3 C_3) +0.0464214 (m_2 m_3) +0.0350205 (m_1 m_2 C_1 C_2) +0.116183 (m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (23, 'down_proj', 66)

`predicted normalized change = -0.310588 (m_1) -0.166022 (m_0) +0.0667852 (m_3 L_3) +0.0796287 (m_2 L_2) +0.0288622 (m_0 m_3 C_0 C_3) +0.0411619 (m_2 m_3 L_2 L_3) +0.0695401 (m_1 m_2 C_1 C_2) +0.0502455 (m_1 m_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0186441 (m_2 L_2) +0.0152563 (m_0 C_0) +0.0277802 (m_0 m_3 C_0 C_3) -0.0100922 (m_1) -0.00817296 (m_3 L_3) -0.00410697 (m_1 m_3 C_1 C_3) -0.00691814 (m_0 m_1 C_0 C_1) +0.0249363 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
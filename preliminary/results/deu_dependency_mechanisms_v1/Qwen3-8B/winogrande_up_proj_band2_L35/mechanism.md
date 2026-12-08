# Local dependency mechanism

Motif: `winogrande_up_proj_band2_L35`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (34, 'up_proj', 0) | 204.512 | 183.158 |
| 1 | (34, 'down_proj', 4095) | 3.13811 | 1.27554 |
| 2 | (34, 'down_proj', 0) | 336.479 | 236.573 |
| 3 | (34, 'up_proj', 13) | 19.5966 | 18.4092 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (35, 'up_proj', 32)

`predicted normalized change = +0.57608 (m_0 L_0) -0.188255 (m_1 L_1) +0.101521 (m_2 C_2) -0.0780968 (m_0 m_1) -0.071706 (m_0 m_2 L_0 L_2) +0.0417695 (m_0 m_1 C_0 C_1) +0.0159041 (m_1 m_2 L_1 L_2) +0.190781 (m_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 35)

`predicted normalized change = +1.44991 (m_0 L_0) +0.546578 (m_3 L_3) +0.46361 (m_2 L_2) +0.600233 (m_0 m_2 C_0 C_2) +0.721963 (m_0 m_3 L_0 L_3) -0.422302 (m_0 m_3) -0.131855 (m_0 m_2 L_0 L_2) +1.26881 (m_0 C_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (35, 'down_proj', 10)

`predicted normalized change = +0.418723 (m_0 C_0) +0.196472 (m_2 L_2) +0.127163 (m_3) +0.00377933 (m_0 m_2 L_0 L_2) +0.249566 (m_0 m_3 C_0 C_3) +0.024276 (m_2 m_3 C_2 C_3) +0.219599 (m_0 m_3 L_0 L_3) +0.406381 (m_0 L_0)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0175357 (m_0) -0.0172189 (m_0 m_1 C_0 C_1) -0.0128969 (m_0 m_2 L_0 L_2) -0.0175213 (m_0 m_1 L_0 L_1) -0.0256821 (m_0 m_1) +0.00261605 (m_3 C_3) +0.00368072 (m_0 m_2 C_0 C_2) -0.0184042 (m_0 m_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
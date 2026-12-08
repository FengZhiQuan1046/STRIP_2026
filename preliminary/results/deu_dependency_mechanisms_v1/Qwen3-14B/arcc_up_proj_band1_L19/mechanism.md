# Local dependency mechanism

Motif: `arcc_up_proj_band1_L19`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (18, 'down_proj', 162) | 1.85904 | 0.379228 |
| 1 | (18, 'up_proj', 1) | 12.5948 | 5.61997 |
| 2 | (18, 'down_proj', 0) | 5.80878 | 6.8839 |
| 3 | (18, 'up_proj', 0) | 8.04235 | 11.654 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (19, 'up_proj', 98)

`predicted normalized change = +0.182756 (m_0 L_0) -0.093465 (m_1 L_1) -0.0690245 (m_3) +0.00517586 (m_0 m_1) +0.0265682 (m_0 m_3) -0.012879 (m_1 m_3 L_1 L_3) +0.0818718 (m_1) -0.00424346 (m_0 m_3 C_0 C_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (19, 'down_proj', 36)

`predicted normalized change = +0.202798 (m_2) -0.283003 (m_3 C_3) -0.170999 (m_1 C_1) -0.0828951 (m_1 m_2 L_1 L_2) +0.239018 (m_2 C_2) -0.0177337 (m_1 m_3 L_1 L_3) -0.461177 (m_1) -0.41189 (m_1 L_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (19, 'down_proj', 0)

`predicted normalized change = -0.143903 (m_2) -0.375182 (m_2 L_2) -0.1418 (m_2 C_2)`

Selected terms: 3; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.00781936 (m_2 L_2) -0.00549346 (m_3 L_3) +0.00574006 (m_1 C_1) +0.00150105 (m_0 L_0) +0.00324553 (m_0 m_2 C_0 C_2) +0.00173319 (m_2 m_3 C_2 C_3) -0.00148069 (m_1 m_3) -0.00690964 (m_2 m_3 L_2 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
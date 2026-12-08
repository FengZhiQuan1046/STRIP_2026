# Local dependency mechanism

Motif: `arce_down_proj_band1_L20`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (19, 'down_proj', 0) | 7.23866 | 33.7126 |
| 1 | (19, 'down_proj', 3) | 1.59966 | 4.74073 |
| 2 | (19, 'up_proj', 17) | 10.8746 | 3.40803 |
| 3 | (19, 'up_proj', 18) | 6.31683 | 1.8039 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (20, 'down_proj', 20)

`predicted normalized change = -0.939681 (m_0 L_0) +0.290262 (m_1 C_1) +0.152017 (m_3 L_3) +0.0646896 (m_0 m_2 C_0 C_2) -0.513874 (m_0 C_0) +0.104581 (m_1 L_1) -0.0361461 (m_2 C_2) -0.0369733 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (20, 'down_proj', 39)

`predicted normalized change = +0.625317 (m_0) -0.315922 (m_1) +0.081276 (m_2 L_2) -0.138777 (m_1 m_2) -0.508021 (m_0 C_0) -0.00611537 (m_0 m_1 C_0 C_1) +0.179143 (m_1 C_1) +0.0861794 (m_0 m_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (20, 'up_proj', 12)

`predicted normalized change = +0.475937 (m_2 L_2) +0.329926 (m_0 L_0) -0.157407 (m_3 L_3) +0.0551878 (m_0 m_3 C_0 C_3) -0.0195493 (m_0 m_2 C_0 C_2) +0.0626394 (m_2 C_2) +0.0323976 (m_2 m_3) -0.157188 (m_0)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0613302 (m_0) -0.0111448 (m_1 L_1) +0.00506527 (m_0 m_1 C_0 C_1) -0.0131454 (m_3 C_3) +0.0393216 (m_0 C_0) -0.0420431 (m_0 m_2 L_0 L_2) -0.00165786 (m_2 L_2) +0.00312398 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
# Local dependency mechanism

Motif: `siqa_up_proj_band2_L38`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (37, 'down_proj', 1) | 31.8871 | 46.3874 |
| 1 | (37, 'up_proj', 2) | 25.7933 | 33.5482 |
| 2 | (37, 'up_proj', 0) | 119.394 | 126.426 |
| 3 | (37, 'down_proj', 0) | 122.541 | 143.07 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (38, 'up_proj', 5)

`predicted normalized change = +0.358851 (m_1) +0.649017 (m_2) +0.452664 (m_0 L_0) +0.538091 (m_0 m_2 C_0 C_2) -0.187711 (m_0 m_1 L_0 L_1) +0.194887 (m_0) +0.283769 (m_1 L_1) +0.0284059 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (38, 'down_proj', 5116)

`predicted normalized change = +0.420083 (m_1) +0.478818 (m_0 L_0) +0.475433 (m_3 L_3) +0.333677 (m_2) +0.408038 (m_0 m_2 L_0 L_2) +0.205632 (m_2 m_3) -0.113657 (m_0 m_1 C_0 C_1) +0.058331 (m_0 m_3)`

Selected terms: 8; ridge alpha: 0.1. Target normalization is stored in result.json.

### Target (38, 'up_proj', 3)

`predicted normalized change = +0.309427 (m_1 L_1) +0.348229 (m_2 L_2) -0.14756 (m_3 L_3) -0.0578711 (m_0 L_0) -0.053618 (m_2 m_3) +0.052413 (m_0 m_2) +0.0170645 (m_0 m_1 L_0 L_1) -0.0188287 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0232402 (m_2 C_2) +0.00982014 (m_1 L_1) +0.0100757 (m_3 C_3) -0.00487089 (m_0 m_3 L_0 L_3) -0.0140003 (m_1 m_3 L_1 L_3) +0.0116909 (m_0 m_2 C_0 C_2) +0.0115101 (m_0 m_1 C_0 C_1) +0.00598425 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
# Local dependency mechanism

Motif: `piqa_up_proj_band1_L20`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (19, 'down_proj', 0) | 6.42199 | 34.8501 |
| 1 | (19, 'up_proj', 2) | 5.41093 | 7.93387 |
| 2 | (19, 'up_proj', 12) | 6.93162 | 0.990174 |
| 3 | (19, 'up_proj', 17) | 9.54088 | 1.65095 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (20, 'up_proj', 1)

`predicted normalized change = +1.70085 (m_0) -0.271673 (m_1 L_1) -0.174338 (m_2 L_2) +0.32763 (m_0 C_0) +0.121602 (m_0 m_2 C_0 C_2) +0.503382 (m_0 L_0) +0.0128718 (m_2 C_2) +0.0799682 (m_1 C_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (20, 'down_proj', 11)

`predicted normalized change = -0.184325 (m_0 L_0) +0.104967 (m_2 L_2) -0.0827596 (m_3 L_3) -0.058212 (m_0 m_2 C_0 C_2) -0.0154175 (m_0 m_3 C_0 C_3) +0.156175 (m_0 m_3 L_0 L_3) -0.109994 (m_2 m_3 L_2 L_3) -0.154582 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

### Target (20, 'up_proj', 15)

`predicted normalized change = +0.198854 (m_0 L_0) +0.155504 (m_3 L_3) +0.0557199 (m_0 C_0) +0.0187287 (m_0 m_3 C_0 C_3) -0.0596513 (m_0 m_3 L_0 L_3) -0.1114 (m_0) +0.00564835 (m_3 C_3) +0.0135533 (m_0 m_3)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.0306085 (m_0 m_1 C_0 C_1) +0.034721 (m_3 L_3) +0.0293739 (m_0 m_3 C_0 C_3) -0.0293374 (m_1 C_1) -0.144646 (m_0) -0.0232008 (m_0 m_2 L_0 L_2) -0.0800119 (m_0 L_0) -0.0551498 (m_0 C_0)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
# Local dependency mechanism

Motif: `winogrande_up_proj_band1_L16`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (15, 'down_proj', 36) | 0.935173 | 0.186349 |
| 1 | (15, 'down_proj', 0) | 5.02085 | 3.57123 |
| 2 | (15, 'up_proj', 0) | 5.40235 | 0.636556 |
| 3 | (15, 'up_proj', 54) | 3.58943 | 1.94035 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (16, 'up_proj', 34)

`predicted normalized change = +0.262574 (m_0 L_0) +0.14837 (m_1) +0.157047 (m_2 L_2) +0.14142 (m_3 L_3) -0.0392925 (m_0 m_2) +0.0376441 (m_1 m_2 L_1 L_2) +0.0317776 (m_0 m_1 L_0 L_1) -0.0277467 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (16, 'down_proj', 0)

`predicted normalized change = +0.670664 (m_1 L_1) +0.213255 (m_2 L_2) +0.116989 (m_3 L_3) -0.131489 (m_1 m_2 L_1 L_2) -0.0545014 (m_1 m_3 C_1 C_3) -0.0634301 (m_2 m_3 L_2 L_3) +0.129619 (m_1) -0.0544635 (m_1 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (16, 'down_proj', 31)

`predicted normalized change = -0.687249 (m_1 L_1) -0.0493028 (m_1 m_3 C_1 C_3) -0.00666776 (m_3 L_3) -0.00433675 (m_1 C_1) +0.00126498 (m_1 m_3 L_1 L_3) -0.0118315 (m_3 C_3) +0.286023 (m_1) -0.00934814 (m_1 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0164326 (m_2 L_2) -0.0187532 (m_1 C_1) -0.0189737 (m_2 m_3 C_2 C_3) -0.0136777 (m_0 L_0) -0.013682 (m_2 C_2) -0.0172988 (m_1 m_3 C_1 C_3) +0.0064365 (m_1 m_3) +5.5189e-05 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
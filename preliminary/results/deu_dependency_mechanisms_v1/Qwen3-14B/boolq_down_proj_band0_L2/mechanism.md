# Local dependency mechanism

Motif: `boolq_down_proj_band0_L2`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (1, 'down_proj', 0) | 4.23899 | 4.36876 |
| 1 | (1, 'up_proj', 8) | 17.8737 | 16.0155 |
| 2 | (1, 'up_proj', 7) | 5.33065 | 6.83615 |
| 3 | (1, 'up_proj', 1) | 18.4734 | 10.3283 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (2, 'down_proj', 5)

`predicted normalized change = -7.39049 (m_0 L_0) +4.40296 (m_0 m_3) +1.61949 (m_0 m_1 L_0 L_1) +0.693236 (m_1 L_1) +1.36598 (m_0 m_2) -0.290912 (m_2 C_2) -0.14006 (m_3 L_3) +0.159253 (m_1 m_3 L_1 L_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (2, 'down_proj', 1)

`predicted normalized change = -29.0711 (m_0 L_0) +4.02586 (m_0 m_3) +1.54946 (m_0 m_2) -0.337019 (m_2) -0.297091 (m_3 L_3) +0.368684 (m_0 m_2 L_0 L_2) +23.7059 (m_0) +0.118884 (m_2 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (2, 'down_proj', 0)

`predicted normalized change = +4.42689 (m_0 L_0) -2.45099 (m_0 m_3 C_0 C_3) -0.915053 (m_0 m_1 L_0 L_1) -0.180834 (m_1 C_1) +0.0957404 (m_2 m_3) -0.383741 (m_0 m_2) +0.110249 (m_2) +0.142374 (m_1 m_3)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = -0.0147839 (m_0 L_0) +0.0303255 (m_0 m_3 L_0 L_3) +0.00639315 (m_0 m_1 C_0 C_1) +0.00163948 (m_0 m_2 C_0 C_2) +0.0161145 (m_0 m_2 L_0 L_2) -0.00104361 (m_1 L_1) -0.0102441 (m_0 C_0) -0.0145217 (m_0)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
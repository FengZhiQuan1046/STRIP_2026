# Local dependency mechanism

Motif: `siqa_down_proj_band2_L39`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (38, 'up_proj', 0) | 270.367 | 263.136 |
| 1 | (38, 'down_proj', 0) | 276.449 | 322.644 |
| 2 | (38, 'down_proj', 3) | 77.6409 | 68.4742 |
| 3 | (38, 'down_proj', 1) | 46.5695 | 56.3345 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (39, 'down_proj', 66)

`predicted normalized change = -1.47835 (m_0 C_0) -0.80464 (m_1 L_1) -0.130385 (m_2 m_3 L_2 L_3) -0.406315 (m_2 L_2) -0.791454 (m_0 m_1) -0.426882 (m_3 L_3) +0.374948 (m_0 m_3 C_0 C_3) +0.0497764 (m_0 m_2 C_0 C_2)`

Selected terms: 8; ridge alpha: 10.0. Target normalization is stored in result.json.

### Target (39, 'down_proj', 136)

`predicted normalized change = +0.425266 (m_1) +0.177915 (m_2) +3.3208 (m_0 L_0) +0.33149 (m_0 m_1 C_0 C_1) -0.213461 (m_0 m_2 C_0 C_2) -0.0527469 (m_1 m_2) +0.0917422 (m_0 m_2) -3.12291 (m_0 C_0)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target (39, 'down_proj', 8)

`predicted normalized change = +3.67687 (m_0 L_0) -0.0916082 (m_1 C_1) -0.0492558 (m_2 L_2) +0.0529042 (m_0 m_2 C_0 C_2) -0.0278408 (m_1 m_2) -2.5887 (m_0 C_0) -0.744928 (m_0 m_1) -0.73114 (m_0 m_1 L_0 L_1)`

Selected terms: 8; ridge alpha: 0.01. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.130888 (m_0 L_0) +0.0446478 (m_1 C_1) +0.0198811 (m_2) -0.0878771 (m_0 m_1 L_0 L_1) +0.0797206 (m_0 m_2 C_0 C_2) -0.00336249 (m_3 L_3) +0.103487 (m_0 m_3) +0.0487882 (m_1 m_3 L_1 L_3)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
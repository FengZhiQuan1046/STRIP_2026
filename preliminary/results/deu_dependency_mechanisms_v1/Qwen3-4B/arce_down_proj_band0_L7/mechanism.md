# Local dependency mechanism

Motif: `arce_down_proj_band0_L7`

These fitted equations predict intervention-induced changes. They are empirical response rules, not semantic labels.

| Symbol | Source DEU (layer, module, rank index) | Last-token RMS | Context-mean RMS |
|---|---|---:|---:|
| 0 | (6, 'down_proj', 0) | 1.00673 | 41.0834 |
| 1 | (6, 'down_proj', 5) | 1.84049 | 36.5532 |
| 2 | (6, 'down_proj', 10) | 1.01646 | 10.166 |
| 3 | (6, 'down_proj', 68) | 0.677504 | 17.5649 |

`m_i` is the ablation strength. `L_i` and `C_i` are clean last-token and context-mean source coefficients divided by the training RMS above. Every term vanishes for the clean intervention.

## Dependency rules

### Target (7, 'down_proj', 3)

`predicted normalized change = +1.69089 (m_0) -0.746222 (m_2 L_2) +0.781138 (m_3) +0.968025 (m_1) -1.06144 (m_0 m_1) -0.552206 (m_1 m_3) +0.32198 (m_0 m_2 L_0 L_2) -0.30404 (m_0 m_3)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 9)

`predicted normalized change = +0.406739 (m_1) -0.236127 (m_2) +0.195238 (m_1 m_2) +0.0492758 (m_2 C_2) +0.139787 (m_2 L_2) -0.0912385 (m_1 L_1) +0.015776 (m_1 C_1) +0.0116277 (m_1 m_2 C_1 C_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target (7, 'down_proj', 1541)

`predicted normalized change = -0.460066 (m_1) +0.175149 (m_2) -0.255191 (m_1 m_2) -0.0110883 (m_1 m_2 C_1 C_2) -0.13777 (m_2 L_2) +0.0231741 (m_2 C_2) +0.140721 (m_1 L_1) +0.0772944 (m_1 m_2 L_1 L_2)`

Selected terms: 8; ridge alpha: 1.0. Target normalization is stored in result.json.

### Target answer margin (direct rule, without a mediation claim)

`predicted normalized change = +0.232246 (m_1 L_1) +0.0759733 (m_0 L_0) -0.285938 (m_0 m_1) +0.0637523 (m_2 m_3 L_2 L_3) +0.0286391 (m_0 m_3) -0.0431256 (m_3 L_3) -0.121788 (m_1 m_3) -0.108039 (m_0 m_2 L_0 L_2)`

Selected terms: 8; ridge alpha: 100.0. Target normalization is stored in result.json.

## Validation

Fit uses single and pair interventions on training prompts. Triple/full-group and partial-strength interventions on new test prompts are held out. See result.json for paired comparisons, shuffled edge changes and final-token patch-back outcomes.
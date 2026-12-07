# Many-to-many MLP DEU dependency groups

Each layer has up to three Up and three Down candidates per task, selected on the original training split. All candidate source–target pairs in adjacent layers are measured by all-position single-source ablation. Attention and gate projections execute normally.

For each target, edge strength is mean absolute detector change divided by its clean RMS. A calibration edge requires strength above 1%, excess above same-projection alternative sources above 1%, and positive excess on at least 75% of four calibration prompts. Weakly connected components of calibration edges define groups. They allow branching, merging, multiple members per layer, overlapping task groups, and paths that span only part of the network.

Held-out edge support uses the same rule on four evaluation prompts. Groups and parent sets are fixed before held-out evaluation. Joint-parent residual is the joint detector change minus the sum of individual parent changes on the same prompts. RMS-normalized absolute residuals measure departures from additive effects.

Components without an edge remain outside groups. Their absence from a group requires further pruning validation.

## Qwen3-4B

| Task | Groups | Largest group nodes / layers | Held-out supported / selected edges | Multi-parent targets |
| --- | ---: | --- | ---: | ---: |
| arcc | 1 | 207 / 36 | 317 / 361 | 148 |
| arce | 2 | 205 / 36 | 323 / 378 | 149 |
| boolq | 1 | 204 / 36 | 291 / 341 | 129 |
| obqa | 1 | 212 / 36 | 300 / 355 | 137 |
| piqa | 1 | 209 / 36 | 326 / 362 | 141 |
| siqa | 1 | 207 / 36 | 320 / 368 | 142 |
| winogrande | 1 | 211 / 36 | 300 / 359 | 134 |
| hellaswag | 2 | 202 / 36 | 279 / 334 | 120 |

[Raw groups and interventions](Qwen3-4B/tasks.json)

[Group structure figure](Qwen3-4B/groups.png)
## Qwen3-8B

| Task | Groups | Largest group nodes / layers | Held-out supported / selected edges | Multi-parent targets |
| --- | ---: | --- | ---: | ---: |
| arcc | 1 | 212 / 36 | 349 / 386 | 160 |
| arce | 1 | 207 / 36 | 329 / 372 | 145 |
| boolq | 1 | 211 / 36 | 334 / 371 | 144 |
| obqa | 1 | 210 / 36 | 327 / 365 | 147 |
| piqa | 1 | 212 / 36 | 318 / 364 | 142 |
| siqa | 2 | 208 / 36 | 326 / 369 | 143 |
| winogrande | 1 | 211 / 36 | 332 / 383 | 154 |
| hellaswag | 1 | 211 / 36 | 311 / 360 | 139 |

[Raw groups and interventions](Qwen3-8B/tasks.json)

[Group structure figure](Qwen3-8B/groups.png)
## Qwen3-14B

| Task | Groups | Largest group nodes / layers | Held-out supported / selected edges | Multi-parent targets |
| --- | ---: | --- | ---: | ---: |
| arcc | 2 | 227 / 40 | 377 / 422 | 166 |
| arce | 1 | 233 / 40 | 384 / 431 | 174 |
| boolq | 1 | 235 / 40 | 380 / 444 | 173 |
| obqa | 1 | 232 / 40 | 382 / 421 | 168 |
| piqa | 1 | 233 / 40 | 367 / 414 | 169 |
| siqa | 1 | 234 / 40 | 389 / 434 | 167 |
| winogrande | 1 | 232 / 40 | 362 / 404 | 153 |
| hellaswag | 1 | 229 / 40 | 347 / 402 | 154 |

[Raw groups and interventions](Qwen3-14B/tasks.json)

[Group structure figure](Qwen3-14B/groups.png)

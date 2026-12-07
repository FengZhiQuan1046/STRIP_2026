# Adaptive task-conditioned MLP DEU graph

Candidate counts adapt to each task and projection. The smallest prefix covering 90% of absolute mean calibration salience is used, with a minimum of two for source controls and a compute cap of 12 per projection. Achieved coverage and cap hits are saved. All candidate source–target pairs in adjacent layers are measured by all-position single-source ablation. Attention and gate projections execute normally.

For each target, edge strength is mean absolute detector change divided by its clean RMS. A calibration edge requires strength above 1%, excess above same-projection alternative sources above 1%, and positive excess on at least 75% of four calibration prompts. Weakly connected components of calibration edges define groups. They allow branching, merging, multiple members per layer, overlapping task groups, and paths that span only part of the network.

Held-out edge support uses the same rule on four evaluation prompts. Groups and parent sets are fixed before held-out evaluation. Joint-parent residual is the joint detector change minus the sum of individual parent changes on the same prompts. RMS-normalized absolute residuals measure departures from additive effects.

Components without an edge remain outside groups. Their absence from a group requires further pruning validation.

## Qwen3-4B

| Task | Groups | Largest group nodes / layers | Held-out supported / selected edges | Multi-parent targets |
| --- | ---: | --- | ---: | ---: |
| arcc | 1 | 851 / 36 | 2933 / 3524 | 820 |
| arce | 1 | 848 / 36 | 3093 / 3614 | 803 |
| boolq | 2 | 850 / 36 | 2969 / 3550 | 812 |
| obqa | 1 | 853 / 36 | 2997 / 3532 | 806 |
| piqa | 1 | 854 / 36 | 3017 / 3481 | 820 |
| siqa | 1 | 848 / 36 | 3054 / 3553 | 803 |
| winogrande | 1 | 849 / 36 | 3004 / 3606 | 806 |
| hellaswag | 1 | 852 / 36 | 2755 / 3443 | 801 |

| Task | Candidate / selected nodes | Candidate layers at cap | Test drop KL | Test retain-only KL | Test accuracy full / retained |
| --- | ---: | ---: | ---: | ---: | --- |
| arcc | 864 / 851 | 72 | 10.94 | 11.36 | 66.7% / 25.0% |
| arce | 864 / 848 | 72 | 10.04 | 13.76 | 91.7% / 8.3% |
| boolq | 864 / 851 | 72 | 13.47 | 12.79 | 83.3% / 41.7% |
| obqa | 864 / 853 | 72 | 9.57 | 10.83 | 75.0% / 16.7% |
| piqa | 864 / 854 | 72 | 7.785 | 15.88 | 91.7% / 41.7% |
| siqa | 864 / 848 | 72 | 9.449 | 14.1 | 75.0% / 33.3% |
| winogrande | 864 / 849 | 72 | 11 | 14.43 | 66.7% / 41.7% |
| hellaswag | 864 / 852 | 72 | 8.013 | 10.78 | 66.7% / 0.0% |

Task graphs retain calibration-connected components that contain an output-sensitive anchor. An anchor has a positive mean single-removal answer-margin drop above 0.1, on at least 75% of calibration prompts. Isolated anchors are retained too. Retain-only ablation applies to Up/Down only. Held-out fidelity measures how much behavior the selected graph captures. Candidate caps limit completeness.

[Raw groups and interventions](Qwen3-4B/tasks.json)

[Group structure figure](Qwen3-4B/groups.png)
## Qwen3-8B

| Task | Groups | Largest group nodes / layers | Held-out supported / selected edges | Multi-parent targets |
| --- | ---: | --- | ---: | ---: |
| arcc | 3 | 853 / 36 | 2803 / 3399 | 817 |
| arce | 5 | 852 / 36 | 2899 / 3405 | 804 |
| boolq | 6 | 852 / 36 | 3030 / 3600 | 820 |
| obqa | 2 | 846 / 36 | 2850 / 3372 | 803 |
| piqa | 1 | 850 / 36 | 2841 / 3464 | 823 |
| siqa | 1 | 855 / 36 | 3144 / 3621 | 819 |
| winogrande | 6 | 853 / 36 | 3015 / 3587 | 823 |
| hellaswag | 1 | 851 / 36 | 2640 / 3422 | 817 |

| Task | Candidate / selected nodes | Candidate layers at cap | Test drop KL | Test retain-only KL | Test accuracy full / retained |
| --- | ---: | ---: | ---: | ---: | --- |
| arcc | 864 / 855 | 72 | 23.67 | 22.84 | 66.7% / 25.0% |
| arce | 864 / 856 | 72 | 14.74 | 13.17 | 91.7% / 33.3% |
| boolq | 864 / 857 | 72 | 16.7 | 13.09 | 66.7% / 41.7% |
| obqa | 864 / 847 | 72 | 18.27 | 11.66 | 91.7% / 33.3% |
| piqa | 864 / 850 | 72 | 24.93 | 20.91 | 100.0% / 66.7% |
| siqa | 864 / 855 | 72 | 12.29 | 11.07 | 83.3% / 25.0% |
| winogrande | 864 / 858 | 72 | 15.52 | 20.36 | 75.0% / 50.0% |
| hellaswag | 864 / 851 | 72 | 11.53 | 18.49 | 66.7% / 50.0% |

Task graphs retain calibration-connected components that contain an output-sensitive anchor. An anchor has a positive mean single-removal answer-margin drop above 0.1, on at least 75% of calibration prompts. Isolated anchors are retained too. Retain-only ablation applies to Up/Down only. Held-out fidelity measures how much behavior the selected graph captures. Candidate caps limit completeness.

[Raw groups and interventions](Qwen3-8B/tasks.json)

[Group structure figure](Qwen3-8B/groups.png)
## Qwen3-14B

| Task | Groups | Largest group nodes / layers | Held-out supported / selected edges | Multi-parent targets |
| --- | ---: | --- | ---: | ---: |
| arcc | 1 | 946 / 40 | 3270 / 3910 | 897 |
| arce | 1 | 948 / 40 | 3424 / 3981 | 907 |
| boolq | 1 | 946 / 40 | 3372 / 3967 | 894 |
| obqa | 1 | 945 / 40 | 3371 / 4002 | 915 |
| piqa | 1 | 944 / 40 | 3309 / 3986 | 907 |
| siqa | 1 | 942 / 40 | 3366 / 3881 | 905 |
| winogrande | 1 | 944 / 40 | 3348 / 3961 | 903 |
| hellaswag | 1 | 943 / 40 | 2973 / 3679 | 883 |

| Task | Candidate / selected nodes | Candidate layers at cap | Test drop KL | Test retain-only KL | Test accuracy full / retained |
| --- | ---: | ---: | ---: | ---: | --- |
| arcc | 960 / 946 | 80 | 9.663 | 14.41 | 83.3% / 33.3% |
| arce | 960 / 948 | 80 | 12 | 13.92 | 91.7% / 16.7% |
| boolq | 960 / 946 | 80 | 14.46 | 16.36 | 66.7% / 41.7% |
| obqa | 960 / 945 | 80 | 17.15 | 13.69 | 91.7% / 41.7% |
| piqa | 960 / 944 | 80 | 16.92 | 13.99 | 83.3% / 25.0% |
| siqa | 960 / 942 | 80 | 12.44 | 12.34 | 83.3% / 25.0% |
| winogrande | 960 / 944 | 80 | 13.32 | 12.17 | 83.3% / 33.3% |
| hellaswag | 960 / 943 | 80 | 12.93 | 11.81 | 58.3% / 25.0% |

Task graphs retain calibration-connected components that contain an output-sensitive anchor. An anchor has a positive mean single-removal answer-margin drop above 0.1, on at least 75% of calibration prompts. Isolated anchors are retained too. Retain-only ablation applies to Up/Down only. Held-out fidelity measures how much behavior the selected graph captures. Candidate caps limit completeness.

[Raw groups and interventions](Qwen3-14B/tasks.json)

[Group structure figure](Qwen3-14B/groups.png)

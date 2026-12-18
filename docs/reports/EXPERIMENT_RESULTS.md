# Experiment results

## Reasoning accuracy

Snapshot of completed evaluations on 15 December 2026. Values are percentages. A dash indicates an unavailable result. The V11 rows use only the global half-channel runs. V12 uses the dense INT4 MLP byte budget.

[Qwen3-4B accuracy heatmap](../../logs/summaries/stripv12/Qwen3-4B/oneshot_initial/accuracy_comparison.png)

| Model | Method | ARCC | ARCE | BOOLQ | HELLASWAG | OBQA | PIQA | SIQA | WINOGRANDE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | baselinebf16 | 86.52 | 94.11 | 84.53 | 57.09 | 77.00 | 73.72 | 70.37 | 58.48 |
| Qwen3-4B | baseline8bit | 86.35 | 94.02 | 84.34 | 57.12 | 76.40 | 73.88 | 70.52 | 58.41 |
| Qwen3-4B | baseline4bit | 86.01 | 94.15 | 83.55 | 52.50 | 74.20 | 73.45 | 69.09 | 57.30 |
| Qwen3-4B | stripv11 | 85.32 | 93.86 | — | — | — | — | — | — |
| Qwen3-4B | stripv12_activation | 24.32 | 24.75 | 46.12 | 25.11 | — | — | — | — |
| Qwen3-4B | stripv12_semantic | 23.63 | 26.47 | 45.81 | 24.98 | — | — | — | — |
| Qwen3-4B | stripv12_sensitivity | 25.43 | 25.59 | 39.30 | 24.56 | — | — | — | — |
| Qwen3-8B | baselinebf16 | 91.21 | 96.13 | 86.12 | 65.88 | 85.20 | 84.66 | 75.28 | 66.22 |
| Qwen3-8B | baseline8bit | 91.13 | 96.04 | 86.18 | 65.67 | 84.60 | 84.82 | 75.44 | 65.75 |
| Qwen3-8B | baseline4bit | 89.08 | 95.79 | 85.72 | 63.66 | 83.80 | 83.62 | 74.51 | 64.56 |
| Qwen3-14B | baselinebf16 | 93.17 | 97.43 | 88.96 | — | — | — | — | — |
| Qwen3-14B | baseline8bit | 93.09 | 97.43 | 88.99 | 63.43 | 88.80 | 81.23 | 76.66 | 70.56 |
| Qwen3-14B | baseline4bit | 91.98 | 97.26 | 89.11 | 61.23 | 87.20 | 80.20 | 76.15 | 71.19 |

## Preliminary studies

Each report links to its main figures and tables. The final column provides one starting point per study.

| Study | Report | Figure |
|---:|---|---|
| 1 | [Reasoning DEU circuits across Qwen3](../../preliminary/results/20261207_013906_reasoning_deu_circuits/report.md) | [causal effects](../../preliminary/results/20261207_013906_reasoning_deu_circuits/causal_effects.png) |
| 2 | [Reasoning DEU circuits across Qwen3 (MLP Up/Down only)](../../preliminary/results/20261207_033628_reasoning_deu_circuits_up_down/report.md) | [causal effects](../../preliminary/results/20261207_033628_reasoning_deu_circuits_up_down/causal_effects.png) |
| 3 | [Many-to-many MLP DEU dependency groups](../../preliminary/results/20261207_150455_reasoning_deu_graph_up_down/report.md) | [groups](../../preliminary/results/20261207_150455_reasoning_deu_graph_up_down/Qwen3-14B/groups.png) |
| 4 | [Adaptive task-conditioned MLP DEU graph](../../preliminary/results/20261207_151925_reasoning_deu_graph_adaptive/report.md) | [groups](../../preliminary/results/20261207_151925_reasoning_deu_graph_adaptive/Qwen3-14B/groups.png) |
| 5 | [Exploratory semantic and functional diagnostics of adaptive Up/Down graphs](../../preliminary/results/20261207_201758_graph_interpretability/report.md) | [causal validation](../../preliminary/results/20261207_201758_graph_interpretability/Qwen3-14B/causal_validation.png) |
| 6 | [Multidimensional DEU analysis](../../preliminary/results/20261207_222202_multidimensional_deu_v1/report.md) | [geometry and causality](../../preliminary/results/20261207_222202_multidimensional_deu_v1/Qwen3-14B/geometry_and_causality.png) |
| 7 | [Interventional validation of multi-DEU dependency mechanisms](../../preliminary/results/20261208_001139_deu_dependency_mechanisms_v1/report.md) | [dependency controls](../../preliminary/results/20261208_001139_deu_dependency_mechanisms_v1/Qwen3-14B/dependency_controls.png) |
| 8 | [Equal-information tests of multi-direction group sufficiency, necessity and specificity](../../preliminary/results/20261208_211721_deu_group_sufficiency_v2/report.md) | [equal size paired comparisons](../../preliminary/results/20261208_211721_deu_group_sufficiency_v2/Qwen3-14B/equal_size_paired_comparisons.png) |
| 9 | [Token-cluster reference coordinates for native DEU directions](../../preliminary/results/20261208_225657_token_cluster_basis_v1/report.md) | [dominance and continuity](../../preliminary/results/20261208_225657_token_cluster_basis_v1/Qwen3-14B/dominance_and_continuity.png) |
| 10 | [Cluster-level proportions versus DEU score rank](../../preliminary/results/20261209_040236_cluster_rank_patterns_v1/report.md) | [cross model overview](../../preliminary/results/20261209_040236_cluster_rank_patterns_v1/cross_model_overview.png) |
| 11 | [Direct projection of input tokens onto native DEU directions](../../preliminary/results/20261209_150633_input_token_projection_v1/report.md) | [rank projection overview](../../preliminary/results/20261209_150633_input_token_projection_v1/Qwen3-14B/rank_projection_overview.png) |
| 12 | [Input-token projection with the explicit singular-value factor removed](../../preliminary/results/20261209_202934_input_token_projection_sigma_neutral_v1/report.md) | [ranking ablation overview](../../preliminary/results/20261209_202934_input_token_projection_sigma_neutral_v1/Qwen3-14B/ranking_ablation_overview.png) |
| 13 | [Verb-token projection energy](../../preliminary/results/20261210_001123_input_token_projection_verbs_v1/report.md) | [individual verbs overview](../../preliminary/results/20261210_001123_input_token_projection_verbs_v1/individual_verbs_overview.png) |
| 14 | [Exact token sources of the all-input projection peak](../../preliminary/results/20261210_003911_input_token_peak_attribution_v1/report.md) | [peak token exclusion overview](../../preliminary/results/20261210_003911_input_token_peak_attribution_v1/peak_token_exclusion_overview.png) |
| 15 | [Newline and colon projection energy across model depth](../../preliminary/results/20261210_005139_input_token_peak_depth_v1/report.md) | [colon rank depth heatmap](../../preliminary/results/20261210_005139_input_token_peak_depth_v1/colon_rank_depth_heatmap.png) |
| 16 | [Layer-wise token-category projection energy](../../preliminary/results/20261210_010448_input_token_category_depth_v1/report.md) | [adjectives energy by layer](../../preliminary/results/20261210_010448_input_token_category_depth_v1/figures/adjectives_energy_by_layer.png) |
| 17 | [Evidence audit and a proposed MLP compression method](../../preliminary/results/20261210_012046_mlp_compression_synthesis_v1/report.md) | [stripv6 storage accuracy audit](../../preliminary/results/20261210_012046_mlp_compression_synthesis_v1/stripv6_storage_accuracy_audit.png) |
| 18 | [High-score DEU overlap across different inputs of the same dataset](../../preliminary/results/20261210_013135_deu_sample_overlap_v1/report.md) | [same dataset overlap overview](../../preliminary/results/20261210_013135_deu_sample_overlap_v1/original/same_dataset_overlap_overview.png) |
| 19 | [Attention sources of newline and colon query positions](../../preliminary/results/20261211_012631_format_token_attention_v1/report.md) | [attention summary](../../preliminary/results/20261211_012631_format_token_attention_v1/attention_summary.png) |
| 20 | [Attention sources of formatting tokens other than newline and colon](../../preliminary/results/20261211_013613_other_format_token_attention_v1/report.md) | [attention source summary](../../preliminary/results/20261211_013613_other_format_token_attention_v1/attention_source_summary.png) |
| 21 | [Attention sources of five the-token query positions](../../preliminary/results/20261211_031346_the_token_attention_v1/report.md) | [attention source summary](../../preliminary/results/20261211_031346_the_token_attention_v1/attention_source_summary.png) |
| 22 | [The-token DEU projection energy across model layers](../../preliminary/results/20261211_031911_the_projection_energy_depth_v1/report.md) | [the energy by layer](../../preliminary/results/20261211_031911_the_projection_energy_depth_v1/the_energy_by_layer.png) |
| 23 | [Embedding-cluster experiment: all-layer averages and depth curves](../../preliminary/results/20261211_145426_embedding_cluster_all_layers_v1/report.md) | [cluster share by layer](../../preliminary/results/20261211_145426_embedding_cluster_all_layers_v1/cluster_share_by_layer.png) |
| 24 | [Input-token cluster energy versus DEU score and model depth](../../preliminary/results/20261211_150956_input_cluster_energy_score_depth_v1/report.md) | [centroid mean by deu score rank](../../preliminary/results/20261211_150956_input_cluster_energy_score_depth_v1/absolute/centroid_mean_by_deu_score_rank.png) |

## Pruning, runtime and reference studies

- [stripv4 figures](../../logs/stripv4)
- [stripv5 figures](../../logs/stripv5)
- [stripv6 figures](../../logs/stripv6)
- [stripv6_layer figures](../../logs/stripv6_layer)
- [stripv6_prompt figures](../../logs/stripv6_prompt)
- [stripv7 figures](../../logs/stripv7)
- [stripv11 figures](../../logs/stripv11)
- [stripv12 figures](../../logs/stripv12)
- [STRIPv8 GPU1 inference 與 training overhead 報告](../../logs/stripv8/overhead/legacy_attention_factorization/overhead_report.md)
- [STRIPv8 GPU1 inference 與 training overhead 報告](../../logs/stripv8/overhead/overhead_report.md)
- [STRIPv9 GPU1 overhead 實測報告](../../logs/stripv9/overhead/overhead_report.md)
- [STRIPv10 inference、training 與離線壓縮 overhead 報告](../../logs/stripv10/meta-llama--Meta-Llama-3-8B/overhead/overhead_report.md)
- [NaNA reproduction with Qwen3-14B](../../reference/NaNA_reproduce/results/Qwen--Qwen3-14B/qwen3_14b_bf16_20261205_155651/report.md)
- [Qwen3 adjacent-layer DEU pruning](../../reference/NaNA_reproduce/results/deu_pruning/adjacent_v1/report.md)
- [Qwen3 adjacent-layer DEU pruning](../../reference/NaNA_reproduce/results/deu_pruning/adjacent_v2/report.md)
- [Qwen3 DEU pruning follow-up](../../reference/NaNA_reproduce/results/deu_pruning/followup_v1/report.md)
- [NaNA interpretable directions in Qwen3](../../reference/NaNA_reproduce/results/interpretable_directions/report.en.md)
- [Qwen3 的 NaNA interpretable directions](../../reference/NaNA_reproduce/results/interpretable_directions/report.md)

## Local archive

Detailed plots, per-component scores, profiling traces and machine-readable arrays are stored under `npz_artifacts/` using repository-relative paths. Original expanded reports are in `npz_artifacts/original_reports/`. These files stay on the experiment machine.

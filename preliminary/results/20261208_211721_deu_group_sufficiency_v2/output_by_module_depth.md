# Output sufficiency and necessity: Up/Down and depth separated

These are re-plots of the existing measurements. No model inference, new selection, or training is performed. Each module/depth combination is a separate grouped-bar figure. X names the dataset, actual target-anchor layer, and group size.

| Target module | Depth band | Qwen3-4B | Qwen3-8B | Qwen3-14B |
|---|---|---|---|---|
| up_proj | Shallow | [bars](Qwen3-4B/output_by_module_depth/up_proj_shallow.png) | [bars](Qwen3-8B/output_by_module_depth/up_proj_shallow.png) | [bars](Qwen3-14B/output_by_module_depth/up_proj_shallow.png) |
| up_proj | Middle | [bars](Qwen3-4B/output_by_module_depth/up_proj_middle.png) | [bars](Qwen3-8B/output_by_module_depth/up_proj_middle.png) | [bars](Qwen3-14B/output_by_module_depth/up_proj_middle.png) |
| up_proj | Deep | [bars](Qwen3-4B/output_by_module_depth/up_proj_deep.png) | [bars](Qwen3-8B/output_by_module_depth/up_proj_deep.png) | [bars](Qwen3-14B/output_by_module_depth/up_proj_deep.png) |
| down_proj | Shallow | [bars](Qwen3-4B/output_by_module_depth/down_proj_shallow.png) | [bars](Qwen3-8B/output_by_module_depth/down_proj_shallow.png) | [bars](Qwen3-14B/output_by_module_depth/down_proj_shallow.png) |
| down_proj | Middle | [bars](Qwen3-4B/output_by_module_depth/down_proj_middle.png) | [bars](Qwen3-8B/output_by_module_depth/down_proj_middle.png) | [bars](Qwen3-14B/output_by_module_depth/down_proj_middle.png) |
| down_proj | Deep | [bars](Qwen3-4B/output_by_module_depth/down_proj_deep.png) | [bars](Qwen3-8B/output_by_module_depth/down_proj_deep.png) | [bars](Qwen3-14B/output_by_module_depth/down_proj_deep.png) |

## Overview figures

- Qwen3-4B: [margin errors](Qwen3-4B/output_sufficiency_necessity.png), [accuracy](Qwen3-4B/output_accuracy_by_module_depth.png), [plot data](Qwen3-4B/output_by_module_depth/plot_data.csv).
- Qwen3-8B: [margin errors](Qwen3-8B/output_sufficiency_necessity.png), [accuracy](Qwen3-8B/output_accuracy_by_module_depth.png), [plot data](Qwen3-8B/output_by_module_depth/plot_data.csv).
- Qwen3-14B: [margin errors](Qwen3-14B/output_sufficiency_necessity.png), [accuracy](Qwen3-14B/output_accuracy_by_module_depth.png), [plot data](Qwen3-14B/output_by_module_depth/plot_data.csv).

## Reading guide

- X identifies datasets, not motif indices. Each tick gives the zero-based target-anchor layer L and selected group size k. Each bar is one completed motif, not a dataset-wide average.
- Up/Down classify the TARGET ANCHOR module. Up and Down members can coexist in the source group, and additional downstream targets can use either module.
- Depth bands follow the original target-layer split: shallow/middle/deep are the first/second/final third of model layers. They are displayed in separate panels and separate files.
- margin_s compares the answer margin after retaining only G inside the candidate pool with the clean margin. margin_n compares removing G with removing the full pool. Both are RMS-normalized by full-pool disruption; lower is better.
- Margin bars show saved held-out estimates with exact prompt-bootstrap 95% interval endpoints. The dotted 0.20 line is the reference tolerance, not an accuracy drop. Output support also requires sufficient reference disruption.
- Accuracy bars: clean = original model; remove G = group ablation; keep G in pool = remove pool members outside G. The rest of the model remains active in all conditions.
- Each motif uses 16 held-out examples from its task. Accuracy intervals were not stored and are not invented. Different motifs can share prompts; connected trends and independent-sample significance are not claimed.
- Gray N/A columns are unmeasured cases, not zero scores. Calibration-selected fallback groups can be present; inclusion in these figures does not certify sufficiency or necessity.

Depth ranges: Qwen3-4B/8B use target layers 0–11, 12–23, 24–35; Qwen3-14B uses 0–13, 14–26, 27–39. Missing 14B measurements remain N/A. Each margin panel includes its full saved interval range; vertical scales may differ between panels, so compare values and tick labels. Original mixed-index figures are archived as `output_sufficiency_necessity_legacy_mixed.png`.

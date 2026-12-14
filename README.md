# MediaTek_2026_LoRA
## STRIPv6 with soft prompt tuning

`stripv6_prompt` trains input soft prompts with no LoRA parameters, then reuses the STRIPv6 pruning policy. Both native reasoning and NLG runners preserve complete evaluation scores and the accuracy/projection-mix figures. See [configuration, GPU1 tmux launchers, and output definitions](stripv6_prompt.md).

`stripv6_layer` processes one matrix at a time in numeric layer order, Q → K → V → O → Up → Down, using the original v6 retention search. See [mode and launcher details](stripv6_layer.md).

[STRIPv11 implementation](stripv11.md): split each MLP into two complete smaller MLPs with conserved total width, one BF16 and one with all Gate/Up/Down weights in packed INT4. SVD guides the channel partition. No training or checkpoint saving; Attention is unchanged.

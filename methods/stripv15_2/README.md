# STRIPv15.2 implementation

`data.py` preserves V15.1's training-question split and selects eight shared causal positions per option. `scoring.py` captures original-teacher negative-margin gradients, computes question-level signed perturbation scores and raw DEU-weighted perturbation scores, and normalizes each family across every MLP channel in every layer. `runtime.py` scans every global prefix using exact packed storage, then performs bounded cross-layer exchanges accepted by complete-student choice KL. `plotting.py` exports initial/final counts and score/error diagnostics.

The primary run uses Qwen3-4B, one-bit MLP weight groups, group size 64, unchanged BF16 attention and activations, eight calibration datasets, and whole-model storage savings 0.2, 0.3, 0.4, and 0.5. Each resulting student is evaluated on its own task and all seven transfer tasks. Repair screens candidate local MLP errors using sampled inputs captured from the same current student prefix; full-model KL evaluates interactions before acceptance. No weight refitting is applied.

```bash
bash cmd/stripv15_2_reasoning/run_1bit.sh --run RUN_ID
```

The shell entry point fixes physical GPU 0. Launch it within tmux. Reports are written to `docs/reports/RUN_ID.md`, progress to `logs/summaries/stripv15_2_1bit/Qwen3-4B/RUN_ID/`, numeric artifacts to `npz_artifacts/stripv15_2_1bit/`, and packed checkpoints/predictions to `outputs/stripv15_2_1bit/`. Use `--resume` with the same run ID and configuration to preserve completed evaluations.

The main experiment does not execute the separate score-term, no-repair, or two-bit ablations listed in the method specification.

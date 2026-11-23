# Structure alignment

The Python execution structure is copied from the already ported `KVcache_LoRA_MoE` project, whose runners and local PEFT/model files originate from FisherMoE. `structure_sources.json` records the immediate source files and hashes for models.

- Copy the real Accelerator runners, local PEFT mixin/config/mapping/tuners, backbone classes, and utilities; do not reintroduce the simplified Trainer entrypoint.
- Keep LORA and MOLORA registrations only. Remove PLATE-specific config fields, classes, routing helpers, and runner branches; do not add unrelated FisherMoE baselines.
- Preserve `version_record`, reference material, configs, and existing outputs. The proposed interpretable direction-bank method is not implemented by this structural port.
- Rebuild six task-family/method shell entrypoints from the user's latest associative-array format. Each directory contains only `run.sh`, with project paths pointing to Interpretable_LoRA.
- Provide matching save/load for the copied runners' custom adapter subset and exact parameter-name/shape validation. Prediction loads saved architecture settings and freezes the model.
- Existing tests tied to removed wrappers are replaced with checks of the current mapping, layer lifecycle, and actual train/save/reload flows for both modes across all three task families.

Prior project files are backed up outside the repository under `/tmp/interpretable-before-structure` for this session. Legacy checkpoints are not modified or automatically converted.

# Repository structure and migration

## Code ownership

Root-level Python files are executable task, version-specific and baseline entry points. Algorithms live under `methods/stripv3/` through `methods/stripv14/`. V3–V13 retain their descriptive module filenames inside the version package; V14 retains its existing internal package decomposition.

`core/` owns shared training integration, generation integration, result-path normalization, logging/config helpers and centralized NPZ storage. `data_processing/` owns task preprocessing and reasoning prompt/label adapters. `models/` and `accel/` retain their established package boundaries.

Launchers remain under `cmd/`; reporting/data-preparation/plotting utilities remain under `scripts/`. The root `ver10.sh` is a public convenience launcher. Research-only workflows stay in `analysis/` and `preliminary/`, including their existing outputs, rather than becoming dependencies of the method packages. `reference/` stays external reference material.

## Path contract

- Run public commands from the repository root. Existing `python run_reasoning.py`, `python run_stripv14.py` and `bash cmd/.../run.sh` paths remain valid.
- Imports now use `methods.stripvN.<module>`, `core.<module>` and `data_processing.<module>`. Old flat Python import names are not public compatibility shims.
- V13 plotting subprocesses use `python -m methods.stripv13.stripv13_plots` so package imports resolve correctly.
- Repository-root and external GISP-source lookup is anchored at the corrected module locations, independent of where implementations moved.
- V14 new-run fingerprints and launcher source snapshots reference the relocated source files.
- Existing `logs/`, `outputs/`, `npz_artifacts/`, `cache/`, `data/` and external model-cache paths retain their meaning. No historical result is recomputed or relabeled by this migration.

## Documentation and provenance

Usage guides moved to `docs/guides/`, cross-cutting reports to `docs/reports/`, and the older copied README to `docs/archive/`. Version history stays under `version_record/`. Current documentation links point to the new implementation locations; historical source snapshots and logs retain their original contents.

[The migration map](repository_layout_moves.json) records every moved file or directory. Its keys are former paths and its values are current paths. A directory mapping also applies to its descendants.

Old V14 runs retain their original source fingerprint. Resuming them with reorganized source will fail source validation; use their archived source or start a fresh run. This preserves the meaning of an experiment rather than pretending its source is unchanged. Serialized Python objects that reference old flat module names may likewise require the archived environment; ordinary model state dictionaries do not encode those module import names.

This migration changes source organization and paths. It does not change compression objectives, bit budgets, dataset protocols or historical scores.

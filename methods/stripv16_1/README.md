# V16.1: Joint packed-state adaptive allocation

Implemented method specification: `version_record/ver16.1.md`. Use the existing V16 symmetric binary format and shared-pass task/DEU/gradient signal. Recompute current-model statistics every round. Allocate different counts across layers and MLP/QK/VO using joint local quantization-package costs under exact whole-model storage constraints.

`statistics.py` captures both module types and sampled Gate/Up/pre-Down values in the existing passes. `packages.py` repacks complete proposed masks from original BF16 masters, includes old Down/O column changes and evaluates joint local perturbations. Attention options pair QK and VO, with analytic first-order QK derivatives and retained mixed terms. `allocation.py` uses discrete dual search plus exact-byte option swaps, retaining the complete archive for two-sided budget repair. Only tiny problems are exhaustively optimized; production allocation is approximate. `runtime.py` commits nested masks and supports round recovery; `lowbit.py` validates the distinct allocation identity before reusing V16's tensor loader.

Default grid: zero, one/two centers and the next packing boundary; center is `ceil(width * final_saving / rounds / 0.85)`. One optional refinement uses quarter-center increments through four centers, plus one new structure and the boundary. This finite prefix grid restricts the search; it is not a fixed per-layer quota or an optimality guarantee. Fail explicitly if no offered allocation satisfies the exact two-sided byte budget.

Defaults: Qwen/Qwen3-4B; INT1/BF16; group 64; no affine offsets; 64,000 training-side tokens per task; all eight reasoning tasks; savings 0.2/0.3/0.4/0.5; 32 rounds; rank 128; seed 0. Official evaluation requests, splits and metrics follow the established runner. Whole-model pass counts match V16; extra packing and local matrix work can be substantial.

```bash
CUDA_VISIBLE_DEVICES=0 RUN_V161_CUDA_TEST=1 /workspace/P78123011/miniconda3/envs/py31014/bin/python -m unittest tests.test_stripv16_1 -v
bash cmd/stripv16_1_reasoning/run_1bit.sh --run RUN_ID
```

Launch production in tmux. `run_stripv16_1.py` writes live English reports under `docs/reports/`, progress and source snapshots under `logs/summaries/stripv16_1_1bit/`, caches under `npz_artifacts/stripv16_1_1bit/`, and deployment checkpoints/predictions under `outputs/stripv16_1_1bit/`. Resume with identical arguments plus `--resume`. Exact reload and serialized-size checks precede evaluation. Only ARC-C allocation figures are exported, without an initial-allocation panel.

Validation records are in `logs/verification/stripv16_1/`. Seven CPU/GPU checks cover shared statistics, actual regrouping, joint Attention cross-terms, discrete byte constraints, nonuniform geometry, interrupted recovery and exact reload. The separate 128-round full-geometry check uses synthetic costs to verify storage feasibility; it is not an accuracy experiment.

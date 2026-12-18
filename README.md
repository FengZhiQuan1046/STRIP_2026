# MediaTek_2026_LoRA

Training, DEU pruning, mixed-precision compression and reasoning/generation experiments.

## Repository layout

| Directory / file | Purpose |
|---|---|
| `run_reasoning.py`, `run_generation.py`, `run_code.py`, `run_glue.py` | Public task entry points; existing command paths are retained |
| `run_stripv13.py`, `run_stripv14.py`, `mlp_baselines.py` | Dedicated compression/baseline entry points |
| [`methods/`](methods/README.md) | V3–V14 algorithm implementations, grouped by version |
| `core/` | Shared runtime integration, logging/configuration, result paths and NPZ storage |
| `data_processing/` | Task loading, preprocessing and reasoning prompt/label construction |
| `models/` | Local model/LoRA implementations and copied model infrastructure |
| `accel/` | Packed-weight kernels, acceleration adapters and benchmarks |
| `cmd/` | Experiment launchers grouped by version and task family |
| `scripts/` | Result exports, summaries, plots, dataset preparation and operational utilities |
| `configs/`, `requirements.txt` | Configuration and environment dependencies |
| [`version_record/`](version_record/revision_index.md) | Method specifications and retrospective minor-version history |
| [`docs/`](docs/README.md) | Usage guides, reports and archived documentation |
| `tests/` | Unit, integration and explicit experiment-protocol checks |
| `analysis/`, `preliminary/`, `plot/` | Research analyses, historical exploratory workflows and plotting helpers |
| `reference/` | External reference implementations and material |
| `data/`, `cache/` | Dataset inputs and local cached resources |
| `logs/` | Logs and readable result summaries, figures, CSV and metric JSON |
| `outputs/` | Predictions and per-run output artifacts; ignored by Git |
| `npz_artifacts/` | Large/intermediate array artifacts; ignored by Git |

The Python project root is this directory. Run commands from here; imports use `methods.stripvN`, `core` and `data_processing`. The local Hugging Face cache remains `/workspace/P78123011/cache` where configured. Historical result/run directories have not been renamed or migrated.

## Common commands

```bash
# Display supported reasoning options without starting an experiment.
python run_reasoning.py --help

# V14: one fresh run, all configured reasoning tasks, no latency/memory profiling.
GPU_ID=0 bash cmd/stripv14_reasoning/run.sh \
  --model Qwen/Qwen3-4B --savings 0.2 0.3 \
  --run my_fresh_v14_run --scores-only

# Unit/integration tests (some tests additionally exercise CUDA if available).
python -m unittest discover -s tests
```

See [V14 implementation](methods/stripv14/README.md), [V11 guide](docs/guides/stripv11.md), [V6 soft prompts](docs/guides/stripv6_prompt.md), and [V6 layer-order pruning](docs/guides/stripv6_layer.md). Different historical dataset/scoring protocols are recorded separately; method names alone do not establish comparable scores.

The file migration map and compatibility boundaries are documented in [repository layout](docs/repository_layout.md).

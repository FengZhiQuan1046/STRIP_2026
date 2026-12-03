"""BF16 LoRA fit followed by GEPQ INT8+ compression; no pruning/recovery."""
import stripv10_runtime
from strip_generation_common import run as run_generation


def run(args):
    return run_generation(args, pruning_runtime=stripv10_runtime, needs_fit_loader=True)

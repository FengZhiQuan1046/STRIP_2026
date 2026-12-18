"""BF16 LoRA fit followed by GEPQ INT8+ compression; no pruning/recovery."""
import methods.stripv10.stripv10_runtime as stripv10_runtime
from core.strip_generation_common import run as run_generation


def run(args):
    return run_generation(args, pruning_runtime=stripv10_runtime, needs_fit_loader=True)

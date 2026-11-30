"""STRIPv8 generation entry point."""
import stripv8_runtime
from strip_generation_common import run as run_generation


def run(args):
    return run_generation(args, pruning_runtime=stripv8_runtime, needs_fit_loader=True,
                          before_fit=stripv8_runtime.log_planned_compression)

"""STRIPv8 generation training and evaluation without post-fit pruning."""
import stripv8_runtime
from strip_generation_common import run as run_generation


def run(args):
    return run_generation(args, pruning_runtime=stripv8_runtime, needs_fit_loader=True,
                          post_fit_pruning=False)

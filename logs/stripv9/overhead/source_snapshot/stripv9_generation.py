"""STRIPv9 generation training and evaluation without post-fit processing."""
import stripv9_runtime
from strip_generation_common import run as run_generation


def run(args):
    return run_generation(args, pruning_runtime=stripv9_runtime, post_fit_pruning=False)

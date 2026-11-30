"""STRIPv4 generation entry point."""
from strip_generation_common import (METRICS, GenerationEvaluator, final_answer, make_loader,
                                     normalize_answer, python_ast, score_answer)
from strip_generation_common import run as run_generation
import stripv4_runtime


def run(args, *, pruning_runtime=stripv4_runtime):
    return run_generation(args, pruning_runtime=pruning_runtime,
                          verify_pruning=args.mode in ('stripv5', 'stripv6'),
                          labeled_calibration=args.mode == 'stripv5')

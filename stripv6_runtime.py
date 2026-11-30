"""Cumulative backbone DEU pruning in cohorts of sixteen matrices."""
import json
import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from stripv4_runtime import (BASES, TARGETS, FactorizedLinear, collect_guide, evaluate,
                             log_record, make_logger as make_structured_logger, rotate)


COHORT_SIZE = 16
RETENTION_PERCENTAGES = tuple(range(95, 0, -5))


def add_arguments(parser):
    group = parser.add_argument_group('STRIPv6 cumulative backbone pruning')
    group.add_argument('--stripv6_guide_samples', type=int, default=16)
    group.add_argument('--stripv6_search_samples', type=int, default=512)
    group.add_argument('--stripv6_verify_samples', type=int, default=128)
    group.add_argument('--stripv6_bases', choices=BASES, nargs='+', default=['native'])
    group.add_argument('--stripv6_block_size', type=int, default=64)
    group.add_argument('--stripv6_align_rank', type=int, default=32)


def prepare(args):
    if args.action != 'train' or args.version in {'statistics', 'gradient'} or args.time:
        raise ValueError('STRIPv6 requires a complete train-mode experiment')
    if args.lora_rank != 32 or set(args.target_modules or TARGETS) != set(TARGETS):
        raise ValueError('STRIPv6 requires rank-32 LoRA on all Q/K/V/O/Up/Down projections')
    if min(args.stripv6_guide_samples, args.stripv6_search_samples, args.stripv6_verify_samples,
           args.stripv6_block_size, args.stripv6_align_rank) < 1:
        raise ValueError('STRIPv6 sample counts, block size, and alignment rank must be positive')
    args.target_modules = list(TARGETS)
    args.stripv6_bases = list(dict.fromkeys(['native', *args.stripv6_bases]))


def make_logger(args):
    return make_structured_logger(args, mode='stripv6')


def retained_rank(directions, percent):
    return max(1, directions * percent // 100)


def energy(detectors, norms, inputs):
    activity = torch.zeros_like(norms)
    count = 0
    for batch in inputs:
        x = batch.to(device=detectors.device, dtype=torch.float32)
        activity += (x @ detectors).square().sum(dim=0)
        count += len(x)
    if not count:
        raise ValueError('STRIPv6 guide needs non-padding activations for every target matrix')
    return activity * norms.square() / count


def plot_rounds(points, task, log_dir, accuracy_label):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    matrices = [row['pruned_matrices'] for row in points]
    accuracies = [row['accuracy'] * 100 for row in points]
    figure = Figure(figsize=(11, 5), layout='constrained')
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot(matrices, accuracies, 'o-', color='#176c8c')
    for row, accuracy in zip(points, accuracies):
        axis.annotate(f"{row['retention_percent']}%", (row['pruned_matrices'], accuracy),
                      xytext=(0, 8), textcoords='offset points', ha='center', fontsize=8)
    task_label = {'arcc': 'ARC-C', 'arce': 'ARC-E', 'boolq': 'BoolQ', 'hellaswag': 'HellaSwag'}.get(task, task)
    axis.set(xlabel='Cumulative projection matrices pruned',
             ylabel=f"{accuracy_label} (%) · {points[0]['samples']:,} examples",
             title=f'{task_label} · Selected retention ratios', xticks=matrices)
    axis.margins(x=0.045, y=0.24)
    axis.grid(alpha=0.25)
    destination = Path(log_dir) / 'cumulative_pruning_accuracy.png'
    temporary = destination.with_name('.cumulative_pruning_accuracy.tmp.png')
    figure.savefig(temporary, dpi=180)
    temporary.replace(destination)


def plot_projection_mix(rounds, task, log_dir):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    labels = {'q_proj': 'Q', 'k_proj': 'K', 'v_proj': 'V', 'o_proj': 'O',
              'up_proj': 'Up', 'down_proj': 'Down'}
    colors = ('#22688d', '#397567', '#654b99', '#a74423', '#9c6419', '#5b6574')
    numbers = [row['round'] for row in rounds]
    totals = [sum(row['projection_counts'].values()) for row in rounds]
    bottoms = [0.0] * len(rounds)
    figure = Figure(figsize=(11, 5), layout='constrained')
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for (kind, label), color in zip(labels.items(), colors):
        shares = [row['projection_counts'].get(kind, 0) / total for row, total in zip(rounds, totals)]
        axis.bar(numbers, shares, bottom=bottoms, color=color, label=label)
        for number, share, bottom in zip(numbers, shares, bottoms):
            if share:
                axis.text(number, bottom + share / 2, f'{share:.1%}', color='white',
                          ha='center', va='center', fontsize=8)
        bottoms = [bottom + share for bottom, share in zip(bottoms, shares)]
    axis.set(title=f'{task.upper()} · Projection types pruned per round',
             xlabel='Pruning round', ylabel='Share of newly pruned projections',
             xticks=numbers, ylim=(0, 1))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.legend(ncols=len(labels), loc='lower center', bbox_to_anchor=(0.5, -0.25), frameon=False)
    destination = Path(log_dir) / 'pruning_projection_mix.png'
    temporary = destination.with_name('.pruning_projection_mix.tmp.png')
    figure.savefig(temporary, dpi=180)
    temporary.replace(destination)


@torch.no_grad()
def run(model, guide_loader, eval_loader, args, logger, *, search_loader, verify_loader,
        evaluator=evaluate, generation=False, accuracy_label='Evaluation accuracy'):
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    modules = {name: module for name, module in model.named_modules()
               if hasattr(module, 'lora_A') and len(module.lora_A)}
    expected = {name for name, _ in model.named_modules() if name.rsplit('.', 1)[-1] in TARGETS}
    if (not modules or set(modules) != expected or
            {name.rsplit('.', 1)[-1] for name in modules} != set(TARGETS) or
            any(set(m.lora_A) != {'LORA'} or m.lora_A['LORA'].weight.shape[0] != 32
                or m.fan_in_fan_out or m.merged or m.disable_adapters
                or m.active_adapters != ['LORA'] or m.lora_B['LORA'].bias is not None
                for m in modules.values())):
        raise ValueError('STRIPv6 requires only rank-32 LoRA on every target projection')
    originals = {name: module.base_layer for name, module in modules.items()}
    if any(min(layer.weight.shape) < 2 for layer in originals.values()):
        raise ValueError('STRIPv6 requires at least two directions per target matrix')
    remaining = modules.copy()
    dense = {name: layer.weight.numel() * layer.weight.element_size()
             for name, layer in originals.items()}
    bytes_per_rank = {name: sum(layer.weight.shape) * layer.weight.element_size()
                      for name, layer in originals.items()}
    storage = sum(dense.values())
    log_record(logger, 'hyperparameters', verified_target_count=len(modules), cohort_size=COHORT_SIZE,
               actual_guide_samples=len(guide_loader.dataset), actual_search_samples=len(search_loader.dataset),
               actual_verify_samples=len(verify_loader.dataset), svd_dtype='float32', decomposition='backbone_only')

    def measure(loader, phase, **metadata):
        score, predictions = evaluator(model, loader, device)
        if not generation:
            logits, targets = predictions
            score['loss'] = F.cross_entropy(logits, targets).item()
        log_record(logger, 'evaluation', phase=phase, **metadata, **score)
        return score, predictions

    intact, _ = measure(eval_loader, 'baseline', pruned_matrices=0, factor_bytes=storage)
    search, _ = measure(search_loader, 'search_baseline', pruned_matrices=0)
    verify, _ = measure(verify_loader, 'verification_baseline', pruned_matrices=0)
    points = [dict(round=0, pruned_matrices=0, retention_percent=100, factor_bytes=storage, **intact)]
    rounds = []
    native = {}
    # Cache the FP32 right basis on the host, then reuse it as guide activations change.
    for name in tqdm(modules, desc='STRIPv6 FP32 SVD', unit='matrix'):
        weight = originals[name].weight
        driver = {'driver': 'gesvd'} if weight.is_cuda else {}
        u, singular, vh = torch.linalg.svd(weight.float(), full_matrices=False, **driver)
        native[name] = (vh.T.contiguous().cpu(), singular.cpu())
        del u, singular, vh

    def install(cohort, factors, widths):
        for name in cohort:
            left, right = factors[name]
            width = widths[name]
            modules[name].base_layer = FactorizedLinear(
                left[:, :width].contiguous(), right[:, :width].contiguous(), originals[name].bias)

    def restore(names):
        for name in names:
            modules[name].base_layer = originals[name]

    try:
        for round_number in range(1, math.ceil(len(modules) / COHORT_SIZE) + 1):
            guide = collect_guide(model, remaining, guide_loader, device)
            ranking = {}
            native_order = {}
            for name in tqdm(remaining, desc=f'STRIPv6 round {round_number} guide ranking', unit='matrix'):
                detectors, singular = native[name]
                scores = energy(detectors.to(device), singular.to(device), guide[name])
                order = scores.argsort(descending=True, stable=True)
                width = retained_rank(len(order), 50)
                ranking[name] = (scores[order[width:]].sum() / scores.sum().clamp_min(1e-30)).item()
                native_order[name] = order
            cohort = sorted(remaining, key=lambda name: (ranking[name], name))[:COHORT_SIZE]
            cumulative = len(modules) - len(remaining) + len(cohort)
            trials = []
            best_key = None
            best = None
            prior_accuracy = search['accuracy']
            log_record(logger, 'evaluation', phase='round_reference', round=round_number,
                       retention_percent=100, pruned_matrices=cumulative - len(cohort),
                       **search)
            for basis in args.stripv6_bases:
                factors = {}
                for name in cohort:
                    detectors = native[name][0].to(device)
                    weight = originals[name].weight.float()
                    if basis == 'native':
                        order = native_order[name]
                        right = detectors[:, order[:retained_rank(len(order), max(RETENTION_PERCENTAGES))]]
                        left = weight @ right
                    else:
                        generator = torch.Generator().manual_seed(args.seed)
                        rotated, _ = rotate(detectors, modules[name], basis, args.stripv6_block_size,
                                            args.stripv6_align_rank, generator)
                        effectors = weight @ rotated
                        scores = energy(rotated, effectors.norm(dim=0), guide[name])
                        order = scores.argsort(descending=True, stable=True)
                        indices = order[:retained_rank(len(order), max(RETENTION_PERCENTAGES))]
                        left, right = effectors[:, indices], rotated[:, indices]
                        del rotated, effectors
                    dtype = originals[name].weight.dtype
                    factors[name] = left.to(dtype), right.to(dtype)
                    del weight
                for percent in tqdm(RETENTION_PERCENTAGES, desc=f'STRIPv6 round {round_number} {basis}', unit='trial'):
                    widths = {name: retained_rank(len(native_order[name]), percent) for name in cohort}
                    trial_storage = storage + sum(widths[name] * bytes_per_rank[name] - dense[name]
                                                  for name in cohort)
                    try:
                        install(cohort, factors, widths)
                        metadata = dict(round=round_number, basis=basis, retention_percent=percent,
                                        pruned_matrices=cumulative,
                                        factor_bytes=trial_storage)
                        score, trial_predictions = evaluator(model, search_loader, device)
                        if not generation:
                            logits, targets = trial_predictions
                            score['loss'] = F.cross_entropy(logits, targets).item()
                        trial = dict(**metadata, **score, accuracy_delta=score['accuracy'] - prior_accuracy)
                        log_record(logger, 'evaluation', phase='search_ratio', round=round_number,
                                   basis=basis, retention_percent=percent, pruned_matrices=cumulative,
                                   accuracy=score['accuracy'])
                        trials.append(trial)
                        key = (-score['accuracy'], trial_storage, score.get('loss', 0.0))
                        if best_key is None or key < best_key:
                            best_key = key
                            best = trial, score, factors, widths
                    finally:
                        restore(cohort)
                del factors
            winner, search, factors, widths = best
            install(cohort, factors, widths)
            del best, factors, guide, native_order
            storage = winner['factor_bytes']
            for name in cohort:
                del remaining[name], native[name]
            verify, _ = measure(verify_loader, 'round_commit', round=round_number,
                                pruned_matrices=cumulative,
                                basis=winner['basis'], retention_percent=winner['retention_percent'],
                                factor_bytes=storage)
            is_final = not remaining
            final, predictions = measure(
                eval_loader, 'pruning' if is_final else 'round_evaluation',
                round=round_number, pruned_matrices=cumulative, factor_bytes=storage,
                retention_percent=winner['retention_percent'], selected=is_final)
            points.append(dict(round=round_number, pruned_matrices=cumulative, factor_bytes=storage,
                               retention_percent=winner['retention_percent'], **final))
            projection_counts = Counter(name.rsplit('.', 1)[-1] for name in cohort)
            rounds.append(dict(round=round_number, selected=winner, verification=verify,
                               evaluation=final, trials=trials, projection_counts=dict(projection_counts)))
            plot_projection_mix(rounds, args.task_name, args.log_dir)
            plot_rounds(points, args.task_name, args.log_dir, accuracy_label)

        if not generation:
            logits, targets = predictions
            predictions = [dict(id=index, prediction=str(pred), predicted_label=str(pred),
                                reference=str(target), correct=pred == target)
                           for index, (pred, target) in enumerate(zip(logits.argmax(-1).tolist(), targets.tolist()))]
        else:
            predictions, _ = predictions
        root = Path(args.output_dir)
        selected = dict(**final, pruned_matrices=len(modules), factor_bytes=storage)
        for filename, content in (
            ('predictions.json', dict(**selected, predictions=predictions)),
            ('stripv6_metrics.json', dict(baseline=intact, selected=selected, rounds=rounds,
                                         cumulative_pruning=points)),
        ):
            path = root / filename
            temporary = path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(content, indent=2))
            temporary.replace(path)
    finally:
        restore(modules)

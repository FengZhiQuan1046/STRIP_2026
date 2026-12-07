#!/usr/bin/env python3
"""Adjacent Qwen3 Wdown DEU interventions and fixed-cardinality mask search."""

import sys as _npz_sys
from pathlib import Path as _NpzPath
_npz_repo = next(parent for parent in _NpzPath(__file__).resolve().parents
                 if (parent / "npz_storage.py").is_file())
_npz_sys.path.insert(0, str(_npz_repo))
from npz_storage import npz_path, npz_glob

import argparse
from contextlib import ExitStack
import csv
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from deu_plot_layout import add_reading_guide
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from nana_qwen import decompose


# Every group has both directions of the same agreement contrast.
AGREEMENT = (
    ('The scientist near the windows', 'The scientists near the window', ' is', ' are'),
    ('The key inside the cabinets', 'The keys inside the cabinet', ' is', ' are'),
    ('The lawyer behind the witnesses', 'The lawyers behind the witness', ' has', ' have'),
    ('The musician beside the dancers', 'The musicians beside the dancer', ' has', ' have'),
    ('The photograph beside the books', 'The photographs beside the book', ' was', ' were'),
    ('The lamp above the paintings', 'The lamps above the painting', ' was', ' were'),
    ('The guard near the visitors', 'The guards near the visitor', ' does', ' do'),
    ('The clerk behind the customers', 'The clerks behind the customer', ' does', ' do'),
    ('The teacher with the notebooks', 'The teachers with the notebook', ' is', ' are'),
    ('The bottle between the boxes', 'The bottles beside the box', ' was', ' were'),
    ('The chef with the assistants', 'The chefs with the assistant', ' has', ' have'),
    ('The actor beside the directors', 'The actors beside the director', ' does', ' do'),
)


def save_json(path, data):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save_npz(path, **arrays):
    path = npz_path(path)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(npz_path(temporary), **arrays)
    temporary.replace(path)


def make_cases(tokenizer):
    cases = []
    for group, (singular, plural, singular_verb, plural_verb) in enumerate(AGREEMENT):
        for prompt, target, foil in ((singular, singular_verb, plural_verb),
                                     (plural, plural_verb, singular_verb)):
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            ids = []
            for completion in (target, foil):
                joined = tokenizer.encode(prompt + completion, add_special_tokens=False)
                if joined[:-1] != prefix:
                    raise ValueError(f'Completion is not a single appended token: {prompt!r}, {completion!r}')
                ids.append(joined[-1])
            cases.append(dict(group=group, split='calibration' if group < 8 else 'test',
                              prompt=prompt, target=target, foil=foil, input_ids=prefix,
                              target_id=ids[0], foil_id=ids[1]))
    return cases


class Sweep:
    def __init__(self, model, cases):
        self.model = model
        self.cases = cases
        self.factors = {}
        self.device = model.get_output_embeddings().weight.device
        self.targets = torch.tensor([case['target_id'] for case in cases], device=self.device)
        self.foils = torch.tensor([case['foil_id'] for case in cases], device=self.device)
        lengths = [len(case['input_ids']) for case in cases]
        width = max(lengths)
        self.mask = torch.tensor([[0] * (width - n) + [1] * n for n in lengths], device=self.device)
        self.inputs = torch.tensor([[0] * (width - n) + case['input_ids']
                                    for n, case in zip(lengths, cases)], device=self.device)
        self.positions = (self.mask.cumsum(-1) - 1).clamp_min(0)

    def factors_for(self, layer):
        if layer not in self.factors:
            weight = self.projection(layer).weight
            u, s, vh = decompose(weight)
            rng = torch.Generator(device=self.device).manual_seed(1000 + layer)
            probe = torch.randn(vh.shape[1], 4, generator=rng, device=self.device)
            reference = weight.float() @ probe
            error = float((u @ (s[:, None] * (vh @ probe)) - reference).norm() / reference.norm())
            if not np.isfinite(error) or error > 2e-4:
                raise RuntimeError(f'Layer {layer}: SVD reconstruction error {error}')
            print(f'SVD layer {layer:02d}: relative error {error:.3g}', flush=True)
            self.factors[layer] = (u, s, vh)
        return self.factors[layer]

    def projection(self, layer):
        return self.model.model.layers[layer].mlp.down_proj

    @torch.inference_mode()
    def forward(self, removed=(), observe=(), rows=None, all_positions=False, masks=None):
        if rows is None:
            rows = slice(None)
        input_ids = self.inputs[rows]
        attention_mask = self.mask[rows]
        position_ids = self.positions[rows]
        n = input_ids.shape[0]
        if masks is None:
            masks = [removed]
        masks = list(masks)
        observed = {}
        by_layer = {}
        for index, mask in enumerate(masks):
            for layer, component in mask:
                by_layer.setdefault(layer, {}).setdefault(index, []).append(component)

        with ExitStack() as stack:
            for layer, selections in by_layer.items():
                u, s, vh = self.factors_for(layer)
                components = sorted({component for group in selections.values() for component in group})
                membership = torch.tensor([[component in selections.get(index, ())
                                            for component in components] for index in range(len(masks))],
                                          device=self.device).repeat_interleave(n, dim=0)
                left = u[:, components] * s[components]
                right = vh[components]

                def ablate(_module, inputs, output, left=left, right=right, membership=membership):
                    positions = slice(None) if all_positions else slice(-1, None)
                    live = inputs[0][:, positions].float()
                    removed_output = ((live @ right.T) * membership[:, None]) @ left.T
                    changed = output.clone()
                    changed[:, positions] = (output[:, positions].float() - removed_output).to(output.dtype)
                    return changed

                stack.callback(self.projection(layer).register_forward_hook(ablate).remove)

            for layer in observe:
                _, s, vh = self.factors_for(layer)

                def capture(_module, inputs, layer=layer, s=s, vh=vh):
                    detector = (inputs[0][:, -1].float() @ vh.T) * s
                    observed[layer] = detector.reshape(len(masks), n, -1)

                stack.callback(self.projection(layer).register_forward_pre_hook(capture).remove)

            logits = self.model(input_ids=input_ids.repeat(len(masks), 1),
                                attention_mask=attention_mask.repeat(len(masks), 1),
                                position_ids=position_ids.repeat(len(masks), 1),
                                use_cache=False, logits_to_keep=1).logits[:, -1].float()
        return logits.reshape(len(masks), n, -1), observed

    def metrics(self, logits, clean_logits, rows=slice(None)):
        target = self.targets[rows]
        foil = self.foils[rows]
        cases = torch.arange(target.numel(), device=self.device)
        log_probs = logits.log_softmax(-1)
        clean_log_probs = clean_logits.log_softmax(-1)
        kl = (clean_log_probs.exp() * (clean_log_probs - log_probs)).sum(-1).clamp_min(0)
        scores = torch.stack((logits[..., cases, target], logits[..., cases, foil],
                              -log_probs[..., cases, target], kl), dim=-1)
        return scores.cpu().numpy()


METRICS = ('target_logit', 'foil_logit', 'target_nll', 'kl_full_to_pruned')


def sample_sources(energy, count, rng):
    # Sample evenly across singular rank and low/high calibration activation energy.
    bins = np.array_split(np.arange(len(energy)), 4)
    strata = []
    for indices in bins:
        strata.extend(np.array_split(indices[np.argsort(energy[indices])], 2))
    sizes = [count // len(strata) + (i < count % len(strata)) for i in range(len(strata))]
    return np.sort(np.concatenate([rng.choice(indices, size=size, replace=False)
                                   for indices, size in zip(strata, sizes)]))


def evaluate_padded(sweep, masks, batch_size, **kwargs):
    # Keep the CUDA GEMM shapes fixed even for the last, incomplete mask batch.
    logits, captured = sweep.forward(masks=[*masks, *([()] * (batch_size - len(masks)))], **kwargs)
    return logits[:len(masks)], {layer: values[:len(masks)] for layer, values in captured.items()}


def layer_pair(sweep, layer, calibration, count, rng, output, batch_size):
    next_layer = layer + 1
    clean, observed = evaluate_padded(sweep, [()], batch_size, observe=(layer, next_layer))
    source_clean = observed[layer][0].cpu().numpy()
    target_clean = observed[next_layer][0].cpu().numpy()
    source_energy = np.mean(source_clean[calibration] ** 2, axis=0)
    sources = sample_sources(source_energy, count, rng)
    u, singular, _ = sweep.factors_for(next_layer)
    head = sweep.model.get_output_embeddings().weight
    effector = (head[sweep.targets].float() @ u).cpu().numpy()
    interventions = [((layer, int(i)),) for i in sources]
    chunks = []
    output_metrics = []
    for start in range(0, count, batch_size):
        logits, captured = evaluate_padded(sweep, interventions[start:start + batch_size],
                                           batch_size, observe=(next_layer,))
        chunks.append(captured[next_layer].cpu().numpy())
        output_metrics.append(sweep.metrics(logits, clean))
    detector = np.concatenate(chunks)
    baseline = target_clean * effector
    scores = detector * effector
    delta = scores - baseline
    save_npz(output / f'layers_{layer:02d}_{next_layer:02d}.npz',
             source_components=sources, source_detector_baseline=source_clean, source_energy=source_energy,
             source_singular=sweep.factors_for(layer)[1].cpu().numpy(), target_singular=singular.cpu().numpy(),
             target_detector_baseline=target_clean, target_detector_pruned=detector,
             target_effector=effector, score_baseline=baseline, score_pruned=scores, delta=delta,
             output_metrics=np.concatenate(output_metrics))
    signed = delta[:, calibration].mean(axis=1)
    absolute = np.abs(delta[:, calibration]).mean(axis=1)
    pos_row, pos_dst = np.unravel_index(signed.argmax(), signed.shape)
    neg_row, neg_dst = np.unravel_index(signed.argmin(), signed.shape)
    strongest = np.unravel_index(absolute.argmax(), absolute.shape)
    source_row, dest = strongest
    same_rank = np.array_split(np.arange(signed.shape[1]), 4)[4 * dest // signed.shape[1]]
    control = int(rng.choice(same_rank[same_rank != dest]))
    candidates = [('increase', int(sources[pos_row]), int(pos_dst)),
                  ('decrease', int(sources[neg_row]), int(neg_dst)),
                  ('matched_random', int(sources[source_row]), control),
                  ('largest_absolute', int(sources[source_row]), int(dest))]
    return signed, absolute, sources, candidates


def four_cells(sweep, layer, source, target):
    first, second = (layer, source), (layer + 1, target)
    masks = [(), (first,), (second,), (first, second)]
    cells = []
    for all_positions in (False, True):
        logits, _ = sweep.forward(masks=masks, all_positions=all_positions)
        cells.append(sweep.metrics(logits, logits[:1]))
    return np.stack(cells)


def choose_pool(candidates, layer_count):
    ordered = sorted(candidates, key=lambda item: item['calibration_mean_abs_delta'], reverse=True)
    pool = []
    for region in np.array_split(np.arange(layer_count - 1), 3):
        units = []
        for row in ordered:
            if row['layer'] in region and row['kind'] != 'matched_random':
                for unit in [(row['layer'], row['source']), (row['layer'] + 1, row['target'])]:
                    if unit not in pool and unit not in units:
                        units.append(unit)
        pool.extend(units[:4])
    if len(pool) != 12:
        raise ValueError(f'Expected 12 unique search candidates, found {len(pool)}')
    return pool


def search(sweep, pool, calibration, output, batch_size):
    # Search uses global (all-position) masks. Only selected masks see held-out prompts.
    cal_rows = np.flatnonzero(calibration).tolist()
    test_rows = np.flatnonzero(~calibration).tolist()
    cache = {}
    clean_cal, _ = evaluate_padded(sweep, [()], batch_size, rows=cal_rows, all_positions=True)
    clean_test, _ = evaluate_padded(sweep, [()], batch_size, rows=test_rows, all_positions=True)
    save_npz(output / 'search_baseline_logits.npz', calibration=clean_cal[0].cpu().numpy(),
             test=clean_test[0].cpu().numpy())

    def evaluate(keys):
        missing = list(dict.fromkeys(key for key in keys if key not in cache))
        for start in range(0, len(missing), batch_size):
            chunk = missing[start:start + batch_size]
            masks = [tuple(pool[i] for i in key) for key in chunk]
            logits, _ = evaluate_padded(sweep, masks, batch_size, rows=cal_rows, all_positions=True)
            cache.update(zip(chunk, sweep.metrics(logits, clean_cal, cal_rows)))
        return [float(cache[key][:, 3].mean()) for key in keys]

    singles = [(i,) for i in range(len(pool))]
    single_losses = evaluate(singles)
    one_shot = tuple(sorted(sorted(range(len(pool)), key=lambda i: (single_losses[i], i))[:4]))
    greedy = ()
    for _ in range(4):
        choices = sorted({tuple(sorted((*greedy, i))) for i in range(len(pool)) if i not in greedy})
        greedy = choices[int(np.argmin(evaluate(choices)))]
    alternatives = list(itertools.combinations(range(len(pool)), 4))
    losses = evaluate(alternatives)
    exhaustive = alternatives[int(np.argmin(losses))]
    chosen = [(), one_shot, greedy, exhaustive]
    masks = [tuple(pool[i] for i in key) for key in chosen]
    chunks = []
    for start in range(0, len(masks), batch_size):
        logits, _ = evaluate_padded(sweep, masks[start:start+batch_size], batch_size,
                                    rows=test_rows, all_positions=True)
        chunks.append(sweep.metrics(logits, clean_test, test_rows))
    tests = np.concatenate(chunks)
    if np.max(tests[0, :, 3]) > 1e-6:
        raise RuntimeError(f'Nonzero KL for matched full-model control: {tests[0, :, 3].max()}')
    keys = sorted(cache, key=lambda key: (len(key), key))
    save_npz(output / 'search_metrics.npz',
             calibration_masks=np.array([np.isin(np.arange(len(pool)), key) for key in keys]),
             calibration_metrics=np.stack([cache[key] for key in keys]), test_metrics=tests)
    names = ('full', 'one_shot', 'recomputed_greedy', 'exhaustive')
    summary = []
    for index, (name, key) in enumerate(zip(names, chosen)):
        heldout = tests[index]
        summary.append(dict(method=name, pool_indices=key, mask=[pool[i] for i in key],
                            calibration_kl=float(cache[key][:, 3].mean()) if key else 0.0,
                            test_kl=float(heldout[:, 3].mean()), test_nll=float(heldout[:, 2].mean()),
                            test_margin=float((heldout[:, 0] - heldout[:, 1]).mean()),
                            test_agreement_accuracy=float((heldout[:, 0] > heldout[:, 1]).mean())))
    save_json(output / 'search.json', {'pool': pool, 'budget': 4, 'alternatives': len(alternatives),
                                      'test_order': names, 'methods': summary})
    return summary


def plot_model(output, layers, candidates, methods, overview):
    fig, (ax, interaction) = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    fig.suptitle(f'{output.name} | Effects of pruning single DEUs by layer (zero-based layer IDs)')
    ax.plot(layers, [row['test'] for row in overview], 'o-', label='Held-out prompts')
    ax.plot(layers, [row['calibration'] for row in overview], '.--', label='Calibration prompts')
    ax.set(title='Downstream score change',
           xlabel='Pruned layer ID', ylabel='Mean absolute score change')
    ax.legend()
    for kind, label in [('increase', 'Largest score increase'), ('decrease', 'Largest score decrease'),
                        ('largest_absolute', 'Largest absolute score change'), ('matched_random', 'Matched random control')]:
        rows = [row for row in candidates if row['kind'] == kind]
        interaction.plot([row['layer'] for row in rows],
                         [row['test_interaction_all_positions'] for row in rows],
                         '.-', alpha=0.8, label=label)
    interaction.axhline(0, color='gray', linewidth=1)
    interaction.set(title='Interaction between two pruning decisions',
                    xlabel='Pruned layer ID', ylabel='Change in logit-margin cost')
    interaction.legend(ncols=2)
    add_reading_guide(fig, [
        'X-axis (both panels): upstream layer containing the pruned DEU. Layer IDs start at zero.',
        'Top Y-axis: mean absolute score change of the next-layer DEUs, shown separately for calibration and held-out prompts.',
        'Bottom Y-axis: change in the downstream DEU pruning cost when its upstream DEU is also removed. Positive means greater cost.',
        'Bottom colors identify how pairs were selected on calibration prompts. Interaction values are measured on held-out prompts.',
    ])
    fig.savefig(output / 'overview.png', dpi=150)
    plt.close(fig)

    chosen = sorted(set((layers[0], layers[len(layers) // 2], layers[-1])))
    fig, axes = plt.subplots(1, len(chosen), figsize=(15, 6), constrained_layout=True, squeeze=False)
    fig.suptitle(f'{output.name} | Downstream score changes after single-DEU pruning')
    matrices = []
    for layer in chosen:
        with np.load(npz_path(output / f'layers_{layer:02d}_{layer+1:02d}.npz')) as data:
            delta = data['delta'][:, -8:].mean(axis=1)
        # Coarsen the downstream axis for display, preserving the largest signed change in each bin.
        binned = []
        for bin_values in np.array_split(delta, 64, axis=1):
            binned.append(bin_values[np.arange(delta.shape[0]), np.abs(bin_values).argmax(axis=1)])
        matrices.append(np.stack(binned, axis=1))
    limit = max(float(np.quantile(np.abs(m), 0.98)) for m in matrices) or 1e-8
    for ax, layer, matrix in zip(axes[0], chosen, matrices):
        image = ax.imshow(matrix, aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit)
        ax.set(title=f'Prune layer {layer} → measure layer {layer+1}', xlabel='Downstream rank bin',
               ylabel='Upstream sample index')
    fig.colorbar(image, ax=axes.ravel().tolist(), label='Mean score change', extend='both')
    add_reading_guide(fig, [
        'Panels from left to right show early, middle, and late adjacent layers. Each panel names the pruned and measured layers.',
        'X-axis: downstream DEUs grouped by singular-value rank, highest on the left.',
        'Y-axis: index in the sampled upstream DEU list. Each row removes exactly one upstream DEU.',
        'Color: mean held-out score change, after minus before. Each bin shows the largest-magnitude value with its sign. Red rises, blue falls.',
    ])
    fig.savefig(output / 'signed_changes.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    labels = ['Unpruned', 'One-shot ranking', 'Recomputed greedy', 'Exhaustive search']
    for ax, metric, label in zip(axes, ('test_kl', 'test_margin'), ('Held-out KL (lower is better)', 'Held-out logit margin (higher is better)')):
        metric_label = 'KL divergence' if metric == 'test_kl' else 'Logit margin'
        ax.bar(labels, [row[metric] for row in methods], color=['gray', '#4682B4', '#278477', '#B7562A'])
        ax.set(title=label, xlabel='Pruning strategy', ylabel=metric_label)
    fig.suptitle(f'{output.name} | Held-out pruning performance')
    add_reading_guide(fig, [
        'X-axis: unpruned model and three strategies. Each strategy removes four DEUs from the same candidate pool.',
        'Left Y-axis: mean KL divergence from the unpruned model on held-out prompts. Lower is better.',
        'Right Y-axis: mean target logit minus foil logit on held-out prompts. Higher is better.',
    ])
    fig.savefig(output / 'strategy.png', dpi=150)
    plt.close(fig)


def report(root):
    sections = [
        '# Qwen3 adjacent-layer DEU pruning', '',
        'For each pair of adjacent MLP down projections, upstream DEUs are sampled in strata based on singular-value rank and calibration activation energy. '
        'Each intervention removes one rank-one DEU contribution and records the before and after scores of all downstream DEUs for each prompt. '
        'The score is `σⱼ(vⱼᵀz)(uⱼᵀeₜ)`. A positive change means a larger direct contribution to the fixed target token.', '',
        'The layer sweep intervenes on the last prompt position. The four-condition analysis tests last-position and all-position interventions separately. '
        'The interaction is the margin cost of removing the downstream DEU with upstream pruning minus that cost with the upstream DEU retained. '
        'A positive value means downstream removal becomes more costly after upstream removal.', '',
        'The search removes four of 12 calibration-selected DEUs and compares one-shot ranking, recomputed greedy selection, and exhaustive search over 495 masks. '
        'Masks are selected using calibration KL and evaluated on independent held-out prompts. '
        'This subject–verb agreement pilot splits prompts by contrast group.', '',
        'Red indicates a score increase and blue indicates a decrease. The panels show early, middle, and late layers. '
        'Each column groups adjacent downstream ranks and shows the signed value with the largest absolute change in that bin. '
        'The NPZ files retain the full per-layer measurements.', '',
        '| Model | Method | Calibration KL ↓ | Held-out KL ↓ | Held-out margin ↑ | Held-out accuracy |',
        '| --- | --- | ---: | ---: | ---: | ---: |',
    ]
    figures = []
    for name in ('Qwen3-4B', 'Qwen3-8B', 'Qwen3-14B'):
        model_dir = root / name
        payload_path = model_dir / 'search.json'
        if not payload_path.exists():
            sections.append(f'| {name} | In progress | — | — | — | — |')
            continue
        methods = json.loads(payload_path.read_text())['methods']
        for row in methods:
            sections.append(f'| {name} | {row["method"]} | {row["calibration_kl"]:.6g} | '
                            f'{row["test_kl"]:.6g} | {row["test_margin"]:.4f} | '
                            f'{row["test_agreement_accuracy"]:.1%} |')
        figures.extend(['', f'## {name}', '',
                        f'[Layerwise changes and four-condition interactions]({name}/overview.png) · '
                        f'[Signed score-change heatmap]({name}/signed_changes.png) · '
                        f'[Pruning strategy comparison]({name}/strategy.png)', '',
                        f'![{name} Pruning strategies]({name}/strategy.png)', '',
                        f'[Layerwise candidates and controls (CSV)]({name}/interactions.csv) · '
                        f'[Masks and comparison metrics]({name}/search.json) · '
                        f'[Raw data schema]({name}/metadata.json)'])
        if (model_dir / 'concentration_across_deus.png').exists():
            figures.extend(['', 'Each intervention removes one upstream DEU and measures the change in downstream concentration (ΔHHI). '
                            'The across-DEU plot fixes the prompt and measures how strongly scores concentrate in a few downstream DEUs. '
                            'The across-prompt plot fixes a downstream DEU and measures concentration across held-out prompts. '
                            'Red indicates greater concentration and blue indicates greater dispersion. Effector ΔHHI is zero because the basis and LM head are fixed.', '',
                            f'[Change in concentration across downstream DEUs]({name}/concentration_across_deus.png) · '
                            f'[Change in across-prompt concentration per downstream DEU]({name}/concentration_across_prompts.png) · '
                            f'[Concentration data schema]({name}/concentration/metadata.json)'])
        if (model_dir / 'signed_changes_joint_concentration.png').exists():
            figures.extend(['', 'These plots use the same upstream interventions and color scale, with downstream DEUs reordered by calibration scores. '
                            'The first three rank by mean absolute scores. Joint concentration normalizes `|detector × effector|` across prompts '
                            'and computes HHI on a 0–1 scale. Higher values indicate that fewer prompts account for more of the contribution. '
                            'Each cell shows the mean signed held-out score change with the largest magnitude in its rank bin.', '',
                            f'[Detector ranking]({name}/signed_changes_detector.png) · '
                            f'[Effector ranking]({name}/signed_changes_effector.png) · '
                            f'[Detector × effector ranking]({name}/signed_changes_joint.png) · '
                            f'[Joint concentration ranking]({name}/signed_changes_joint_concentration.png)', '',
                            'Scores, DEU IDs, and zero-based ranks are stored per model in '
                            '`signed_changes_ranking_XX_YY.csv`.'])
        with (model_dir / 'interactions.csv').open(newline='') as stream:
            candidates = list(csv.DictReader(stream))
        strongest = [row for row in candidates if row['kind'] == 'largest_absolute']
        controls = [row for row in candidates if row['kind'] == 'matched_random']
        strongest_median, control_median = [
            np.median([abs(float(row['test_interaction_all_positions'])) for row in group])
            for group in (strongest, controls)
        ]
        policies = len({tuple(row['pool_indices']) for row in methods[1:]})
        figures.extend(['', f'The three strategies select {policies} distinct pruning masks. '
                        f'The median absolute held-out four-condition interaction is {strongest_median:.4f} for candidates selected by the largest calibration score change '
                        f'and {control_median:.4f} for controls with the same source and a randomly chosen target in the same rank band.'])
        increases = [row for row in candidates if row['kind'] == 'increase']
        decreases = [row for row in candidates if row['kind'] == 'decrease']
        examples = [max(increases, key=lambda row: float(row['calibration_mean_delta'])),
                    min(decreases, key=lambda row: float(row['calibration_mean_delta']))]
        figures.extend(['', 'The examples below are the largest positive and negative mean score changes selected on the calibration set. DEU and layer IDs start at zero. '
                        'The interaction uses final logit margins under all-position ablation.', '',
                        '| Upstream → downstream layer | DEU IDs | Calibration score change | Held-out score change | Held-out interaction |',
                        '| --- | --- | ---: | ---: | ---: |'])
        for row in examples:
            figures.append(f'| {row["layer"]} → {row["next_layer"]} | {row["source"]} → {row["target"]} | '
                           f'{float(row["calibration_mean_delta"]):+.4f} | '
                           f'{float(row["test_mean_delta"]):+.4f} | '
                           f'{float(row["test_interaction_all_positions"]):+.4f} |')
    temp = root / 'report.md.tmp'
    temp.write_text('\n'.join(sections + figures) + '\n')
    temp.replace(root / 'report.md')


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--model', required=True, choices=('Qwen3-4B', 'Qwen3-8B', 'Qwen3-14B'))
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--sources', type=int, default=32)
    parser.add_argument('--batch-masks', type=int, default=4)
    args = parser.parse_args()
    if not 8 <= args.sources <= 128 or args.batch_masks < 1:
        parser.error('Use 8–128 sources and a positive mask batch size')
    output = args.root / args.model
    output.mkdir(parents=True, exist_ok=True)
    report(args.root)
    save_json(output / 'status.json', {'state': 'loading'})
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(8)
    model_id = f'Qwen/{args.model}'
    repo_result = Path(__file__).parent / 'results' / 'interpretable_directions' / args.model / 'metadata.json'
    revision = json.loads(repo_result.read_text())['revision'] if repo_result.exists() else None
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, cache_dir=args.cache_dir)
    cases = make_cases(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, cache_dir=args.cache_dir,
                                                dtype=torch.bfloat16, device_map={'': 0},
                                                attn_implementation='sdpa').eval()
    sweep = Sweep(model, cases)
    clean, _ = evaluate_padded(sweep, [()], args.batch_masks)
    np.save(output / 'baseline_logits.npy', clean[0].cpu().numpy())
    calibration = np.array([row['split'] == 'calibration' for row in cases])
    save_json(output / 'cases.json', cases)
    layer_count = len(model.model.layers)
    layers = list(range(layer_count - 1))
    save_json(output / 'metadata.json', {
        'model': model_id, 'revision': model.config._commit_hash, 'layers': layer_count,
        'gpu_name': torch.cuda.get_device_name(), 'source_count_per_pair': args.sources,
        'source_sampling': 'seed 42 + layer; four singular-rank bins crossed with a median source energy split',
        'score': 'target detector (including sigma) times target effector (LM head row dot u)',
        'layer_files': {'source_detector_baseline': ['prompt', 'all_source_DEUs'],
                        'score_baseline/target_detector_baseline/target_effector': ['prompt', 'all_target_DEUs'],
                        'score_pruned/delta/target_detector_pruned': ['sampled_source_DEU', 'prompt', 'all_target_DEUs'],
                        'output_metrics': ['sampled_source_DEU', 'prompt', 'metric']},
        'baseline_logits_axes': ['prompt', 'vocabulary'],
        'kl_reference': 'unpruned forward with identical batch shape within each experiment and split',
        'four_cells_axes': ['candidate', 'position_scope', 'mask', 'prompt', 'metric'],
        'position_scope_order': ['last', 'all'], 'four_cells_mask_order': ['full', 'source', 'target', 'both'],
        'search_axes': {'calibration_masks': ['mask', 'pool_unit'],
                        'calibration_metrics': ['mask', 'calibration_prompt', 'metric'],
                        'test_metrics': ['method', 'test_prompt', 'metric']},
        'metrics': METRICS,
    })
    overview, rows = [], []
    for layer in layers:
        rng = np.random.default_rng(42 + layer)
        _, absolute, sources, candidates = layer_pair(
            sweep, layer, calibration, args.sources, rng, output, args.batch_masks)
        archive_path = output / f'layers_{layer:02d}_{layer+1:02d}.npz'
        with np.load(npz_path(archive_path)) as archive:
            delta = archive['delta']
        overview.append({'layer': layer, 'calibration': float(np.abs(delta[:, calibration]).mean()),
                         'test': float(np.abs(delta[:, ~calibration]).mean())})
        cells = []
        for kind, source, target in candidates:
            scores = four_cells(sweep, layer, source, target)
            margins = scores[..., 0] - scores[..., 1]
            interaction = margins[:, 1] - margins[:, 3] - margins[:, 0] + margins[:, 2]
            source_row = int(np.searchsorted(sources, source))
            changes = delta[source_row, :, target]
            rows.append(dict(layer=layer, next_layer=layer+1, kind=kind, source=source, target=target,
                             calibration_mean_abs_delta=float(absolute[source_row, target]),
                             calibration_mean_delta=float(changes[calibration].mean()),
                             test_mean_delta=float(changes[~calibration].mean()),
                             test_interaction_last_position=float(interaction[0, ~calibration].mean()),
                             test_interaction_all_positions=float(interaction[1, ~calibration].mean())))
            cells.append(scores)
        save_npz(output / f'four_cells_{layer:02d}_{layer+1:02d}.npz', metrics=np.stack(cells),
                 source=np.array([row[1] for row in candidates]), target=np.array([row[2] for row in candidates]),
                 kind=np.array([row[0] for row in candidates]))
        save_json(output / 'status.json', {'state': 'layer_sweep', 'finished': layer+1, 'total': len(layers)})
        print(f'{args.model}: layers {layer:02d} → {layer+1:02d} ready', flush=True)
    with (output / 'interactions.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(output / 'layer_overview.json', overview)
    save_json(output / 'status.json', {'state': 'mask_search'})
    methods = search(sweep, choose_pool(rows, layer_count), calibration, output, args.batch_masks)
    plot_model(output, layers, rows, methods, overview)
    save_json(output / 'status.json', {'state': 'complete'})
    report(args.root)


if __name__ == '__main__':
    main()

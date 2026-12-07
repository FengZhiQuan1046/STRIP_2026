#!/usr/bin/env python3
"""Compare downstream concentration before and after pruning one upstream DEU."""

import sys as _npz_sys
from pathlib import Path as _NpzPath
_npz_repo = next(parent for parent in _NpzPath(__file__).resolve().parents
                 if (parent / "npz_storage.py").is_file())
_npz_sys.path.insert(0, str(_npz_repo))
from npz_storage import npz_path, npz_glob

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from deu_plot_layout import add_reading_guide


def hhi(scores, axis):
    """Normalized HHI over magnitudes. All-zero vectors have zero concentration."""
    magnitude = np.abs(scores).astype(np.float64)
    total = magnitude.sum(axis=axis)
    squared_total = np.square(magnitude).sum(axis=axis)
    share_energy = np.divide(squared_total, total**2, out=np.zeros_like(total), where=total > 0)
    n = scores.shape[axis]
    return np.clip((n * share_energy - 1) / (n - 1), 0, 1)


def layer_concentration(path, heldout):
    with np.load(npz_path(path)) as data:
        source = data['source_components']
        clean_detector = data['target_detector_baseline'][heldout]
        pruned_detector = data['target_detector_pruned'][:, heldout]
        effector = data['target_effector'][heldout]
    clean_joint = clean_detector.astype(np.float64) * effector
    pruned_joint = pruned_detector.astype(np.float64) * effector
    result = {'source_components': source, 'prompt_indices': np.flatnonzero(heldout)}
    for axis, label in ((-1, 'across_deus'), (-2, 'across_prompts')):
        for name, clean, pruned in (('detector', clean_detector, pruned_detector),
                                     ('effector', effector, None),
                                     ('joint', clean_joint, pruned_joint)):
            before = hhi(clean, axis)
            after = (hhi(pruned, axis) if pruned is not None
                     else np.broadcast_to(before, (len(source), *before.shape)))
            for suffix, values in (('before', before), ('after', after), ('delta', after - before)):
                result[f'{label}_{name}_{suffix}'] = values
    return result


def plot(model_dir, panels, label, filename, across_deus):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    x_label = 'Held-out prompt ID' if across_deus else 'Downstream rank bin'
    for axes_row, metric in zip(axes, ('detector', 'joint')):
        matrices = [panel[2][f'{label}_{metric}_delta'] for panel in panels]
        if not across_deus:
            grouped = []
            for matrix in matrices:
                rows = np.arange(len(matrix))
                grouped.append(np.stack([chunk[rows, np.abs(chunk).argmax(axis=1)]
                                         for chunk in np.array_split(matrix, 64, axis=1)], axis=-1))
            matrices = grouped
        limit = max(float(np.quantile(np.abs(matrix), 0.98)) for matrix in matrices) or 1e-8
        for ax, (layer, next_layer, data), matrix in zip(axes_row, panels, matrices):
            image = ax.imshow(matrix, aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit)
            source = data['source_components']
            ticks = np.unique(np.linspace(0, len(source) - 1, 6, dtype=int))
            ax.set_yticks(ticks, labels=source[ticks])
            if across_deus:
                prompts = data['prompt_indices']
                ax.set_xticks(np.arange(len(prompts)), labels=prompts)
            ax.set(title=f'Layers {layer} → {next_layer}', xlabel=x_label,
                   ylabel='Pruned upstream DEU ID')
        metric_label = '|Detector|' if metric == 'detector' else '|Detector × effector|'
        fig.colorbar(image, ax=axes_row.tolist(), label=f'{metric_label} ΔHHI', extend='both')
    scope = 'across downstream DEUs' if across_deus else 'across held-out prompts'
    fig.suptitle(f'{model_dir.name} | Pruning-induced concentration change {scope}')
    x_guide = ('X-axis: held-out prompt IDs from cases.json. Each cell measures concentration over all downstream DEUs for that prompt.'
               if across_deus else
               'X-axis: downstream singular-value rank bins, highest on the left. Each bin shows the largest-magnitude signed change.')
    add_reading_guide(fig, [
        'Each column names the pruned layer → measured layer. Top: detector magnitude. Bottom: detector × effector magnitude.',
        x_guide,
        'Y-axis: original ID of the single upstream DEU removed in each row.',
        'Color: normalized HHI after pruning minus baseline HHI. Red means more concentrated and blue means more dispersed.',
    ])
    fig.savefig(model_dir / filename, dpi=150)
    plt.close(fig)


def render(model_dir):
    cases = json.loads((model_dir / 'cases.json').read_text())
    heldout = np.array([case['split'] == 'test' for case in cases])
    metadata = json.loads((model_dir / 'metadata.json').read_text())
    pairs = metadata['layers'] - 1
    selected = (0, pairs // 2, pairs - 1)
    panels = []
    out = model_dir / 'concentration'
    out.mkdir(exist_ok=True)
    for layer in range(pairs):
        tag = f'{layer:02d}_{layer+1:02d}'
        arrays = layer_concentration(model_dir / f'layers_{tag}.npz', heldout)
        np.savez_compressed(npz_path(out / f'layers_{tag}.npz'), **arrays)
        if layer in selected:
            panels.append((layer, layer + 1, arrays))
    plot(model_dir, panels, 'across_deus', 'concentration_across_deus.png', True)
    plot(model_dir, panels, 'across_prompts', 'concentration_across_prompts.png', False)
    (out / 'metadata.json').write_text(json.dumps({
        'metric': 'normalized HHI of absolute scores, (n * sum(shares**2) - 1) / (n - 1)',
        'delta': 'after minus before; positive means more concentrated',
        'prompts': 'held-out rows from cases.json identified by prompt_indices',
        'across_deus': {'before': ['prompt'], 'after/delta': ['ablated_source_deu', 'prompt']},
        'across_prompts': {'before': ['downstream_deu'], 'after/delta': ['ablated_source_deu', 'downstream_deu']},
        'effector': 'unchanged because downstream SVD and the LM head are fixed',
    }, indent=2) + '\n')
    print(f'{model_dir.name}: {pairs} adjacent pairs and two figures', flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    for model in ('Qwen3-4B', 'Qwen3-8B', 'Qwen3-14B'):
        render(args.run_dir / model)


if __name__ == '__main__':
    main()

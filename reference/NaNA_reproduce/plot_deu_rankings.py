#!/usr/bin/env python3
"""Reorder existing adjacent-layer DEU heatmaps using calibration scores."""

import sys as _npz_sys
from pathlib import Path as _NpzPath
_npz_repo = next(parent for parent in _NpzPath(__file__).resolve().parents
                 if (parent / "npz_storage.py").is_file())
_npz_sys.path.insert(0, str(_npz_repo))
from npz_storage import npz_path, npz_glob

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from deu_plot_layout import add_reading_guide


ORDERS = {
    'detector': 'mean |detector|',
    'effector': 'mean |effector|',
    'joint': 'mean |detector × effector|',
    'joint_concentration': 'concentration of |detector × effector|',
}


def concentration(weights):
    total = weights.sum(axis=0)
    shares = np.divide(weights, total, out=np.zeros_like(weights), where=total > 0)
    n = len(weights)
    hhi = (n * np.square(shares).sum(axis=0) - 1) / (n - 1)
    return np.clip(hhi, 0, 1)


def summarize_bins(delta, order):
    rows = np.arange(len(delta))
    return np.stack([values[rows, np.abs(values).argmax(axis=1)]
                     for values in np.array_split(delta[:, order], 64, axis=1)], axis=1)


def render(model_dir):
    cases = json.loads((model_dir / 'cases.json').read_text())
    calibration = np.array([case['split'] == 'calibration' for case in cases])
    meta = json.loads((model_dir / 'metadata.json').read_text())
    pairs = meta['layers'] - 1
    indices = (0, pairs // 2, pairs - 1)
    ordered_panels = {name: [] for name in ORDERS}
    sources = []
    reference_ranges = []
    for layer in indices:
        tag = f'{layer:02d}_{layer+1:02d}'
        with np.load(npz_path(model_dir / f'layers_{tag}.npz')) as archive:
            detector = np.abs(archive['target_detector_baseline'][calibration].astype(np.float64))
            effector = np.abs(archive['target_effector'][calibration].astype(np.float64))
            delta = archive['delta'][:, ~calibration].mean(axis=1)
            sources.append(archive['source_components'])
        scores = {'detector': detector.mean(axis=0), 'effector': effector.mean(axis=0),
                  'joint': (detector * effector).mean(axis=0),
                  'joint_concentration': concentration(detector * effector)}
        ranks = {}
        for name, score in scores.items():
            order = np.argsort(-score, kind='stable')
            ranks[name] = np.argsort(order)
            ordered_panels[name].append(summarize_bins(delta, order))
        reference = summarize_bins(delta, np.arange(delta.shape[1]))
        reference_ranges.append(float(np.quantile(np.abs(reference), 0.98)))
        with (model_dir / f'signed_changes_ranking_{tag}.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['component', *scores, *(f'{name}_rank' for name in scores)])
            for i in range(delta.shape[1]):
                writer.writerow([i, *(values[i] for values in scores.values()),
                                 *(values[i] for values in ranks.values())])

    # Match the scale of the original singular-value-ordered heatmap.
    limit = max(reference_ranges) or 1e-8
    for name, label in ORDERS.items():
        fig, axes = plt.subplots(1, 3, figsize=(15, 6), constrained_layout=True)
        for ax, layer, source_ids, matrix in zip(axes, indices, sources, ordered_panels[name]):
            heatmap = ax.imshow(matrix, aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit)
            ticks = np.unique(np.linspace(0, len(source_ids) - 1, 6, dtype=int))
            ax.set_yticks(ticks, labels=source_ids[ticks])
            ax.set(title=f'Prune layer {layer} → measure layer {layer+1}', xlabel='Downstream rank bin',
                   ylabel='Pruned upstream DEU ID')
        fig.suptitle(f'{model_dir.name} | Downstream score changes ranked by {label}')
        fig.colorbar(heatmap, ax=axes.tolist(), label='Mean score change', extend='both')
        add_reading_guide(fig, [
            'Panels from left to right show early, middle, and late adjacent layers. Each panel names the pruned and measured layers.',
            f'X-axis: downstream DEUs grouped by calibration {label}, highest on the left.',
            *(['Joint magnitude averages absolute contribution across prompts. HHI measures how concentrated that contribution is.']
              if name == 'joint' else []),
            'Y-axis: original ID of the single upstream DEU removed in each row. Rows follow upstream singular-value order.',
            'Color: mean held-out score change, after minus before. Each bin shows the largest-magnitude value with its sign. Red rises, blue falls.',
        ])
        fig.savefig(model_dir / f'signed_changes_{name}.png', dpi=150)
        plt.close(fig)
    print(f'{model_dir.name}: {len(ORDERS)} rank heatmaps and {len(indices)} rank CSVs', flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    for model in ('Qwen3-4B', 'Qwen3-8B', 'Qwen3-14B'):
        render(args.run_dir / model)


if __name__ == '__main__':
    main()

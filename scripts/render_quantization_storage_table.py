"""Render the exact group-64 weight-code and FP32-scale storage comparison."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/summaries/quantization_storage/figures'


def main():
    plt.rcParams.update({'font.family': 'Liberation Serif', 'pdf.fonttype': 42,
                        'ps.fonttype': 42, 'svg.fonttype': 'none'})
    widths = np.array([.68, 2.00, 1.95, 2.05, 1.28])
    left = .12
    edges = np.r_[left, left + np.cumsum(widths)]
    centers = (edges[:-1] + edges[1:]) / 2
    width = float(edges[-1]) + left
    height = 2.38
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis('off')
    ax.text(left, .17, 'Weight Storage per Group of 64 Weights',
            fontsize=12, fontweight='bold', va='center')
    ax.text(left, .37, '1 byte = 8 bits; one FP32 scale per quantized group.',
            fontsize=9, va='center')
    y = .54
    ax.hlines(y, edges[0], edges[-1], linewidth=1.25, color='black')
    headers = ['Format', 'Weight codes\nper group', 'Scale\nper group',
               'Total storage\nper group', 'Effective bits\nper weight']
    for i, label in enumerate(headers):
        ax.text(edges[0] + .02 if i == 0 else centers[i], y + .22, label,
                fontsize=10, fontweight='bold', ha='left' if i == 0 else 'center',
                va='center', linespacing=1.2)
    y += .44
    ax.hlines(y, edges[0], edges[-1], linewidth=.7, color='black')
    for label, code_bytes, scale_bytes in [('BF16', 128, 0), ('1-bit', 8, 4), ('2-bit', 16, 4)]:
        total = code_bytes + scale_bytes
        effective = total * 8 / 64
        cells = [label, f'{code_bytes} bytes ({code_bytes * 8} bits)',
                 'None' if scale_bytes == 0 else '4 bytes (32 bits, FP32)',
                 f'{total} bytes ({total * 8} bits)', f'{effective:g}']
        for i, text in enumerate(cells):
            ax.text(edges[0] + .02 if i == 0 else centers[i], y + .17, text,
                    fontsize=10.2, ha='left' if i == 0 else 'center', va='center',
                    fontweight='bold' if i == 4 else 'normal')
        y += .34
    ax.hlines(y, edges[0], edges[-1], linewidth=1.25, color='black')
    ax.text(left, y + .15, 'Effective bits per weight = total bytes per group × 8 ÷ 64.',
            fontsize=8.6, va='center')
    ax.text(left, y + .30, 'Full groups only; excludes indices and checkpoint metadata.',
            fontsize=8.6, va='center')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in ax.texts:
        bounds = text.get_window_extent(renderer)
        assert fig.bbox.contains(bounds.x0, bounds.y0), text.get_text()
        assert fig.bbox.contains(bounds.x1, bounds.y1), text.get_text()
    OUT.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'pdf', 'svg'):
        dest = OUT / f'weight_storage_group64.{extension}'
        fig.savefig(dest, dpi=300, facecolor='white')
        print(dest.relative_to(ROOT))
    plt.close(fig)


if __name__ == '__main__':
    main()

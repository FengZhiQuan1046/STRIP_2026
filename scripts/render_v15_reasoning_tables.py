"""Render saved Markdown tables as publication-style PNG/PDF/SVG artifacts."""
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'logs/summaries/reasoning_tables/figures'


def emphasize_winners(rows, contender_prefixes=('V15',), reference_prefix='GISP baseline'):
    """Compare displayed task/average scores at each shared target; omit Dense."""
    result = [[value.replace('**', '') for value in row] for row in rows]
    def reference(row):
        return row[0].startswith(reference_prefix)
    def contender(row):
        return row[0].startswith(contender_prefixes)
    for target in {row[2] for row in result}:
        candidates = [i for i, row in enumerate(result) if row[2] == target
                      and (reference(row) or contender(row))]
        if not any(reference(result[i]) for i in candidates):
            continue
        for col in range(3, 12):
            available = [i for i in candidates if result[i][col] != '—']
            if not any(reference(result[i]) for i in available):
                continue
            if not any(contender(result[i]) for i in available):
                continue
            maximum = max(float(result[i][col]) for i in available)
            for i in available:
                if float(result[i][col]) == maximum:
                    result[i][col] = f'**{result[i][col]}**'
    return result


def tables(path):
    lines = path.read_text().splitlines()
    section = 'INT2'
    result = []
    i = 0
    while i < len(lines):
        if lines[i].startswith('## '):
            section = lines[i][3:]
        if lines[i].startswith('| Method |'):
            block = []
            while i < len(lines) and lines[i].startswith('|'):
                block.append([value.strip() for value in lines[i].strip('|').split('|')])
                i += 1
            assert all(len(row) == 13 for row in block)
            result.append((section, block[0], block[2:]))
        else:
            i += 1
    return result


def draw(version, section, header, rows, *, name=None, title=None, footnotes_override=None, caption='Same-task evaluation · Scores (%)'):
    name = name or f'v{version.replace(".", "_")}_{section.split()[0].lower()}_reasoning'
    column_widths = np.array([1.85, 1.20, .45, .48, .48, .48, .68, .48, .44, .44, .80, .56, .62])
    width = float(column_widths.sum()) + .16
    body_height = .215
    heights = [body_height for row in rows]
    top = .38
    table_height = .27 + sum(heights)
    footer_height = .14 * (len(footnotes_override) + 1) if footnotes_override else (.70 if section.startswith('INT0') else .55)
    height = top + table_height + footer_height
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis('off')
    left, right = .08, width - .08
    widths = column_widths
    edges = np.r_[left, left + np.cumsum(widths)]
    centers = (edges[:-1] + edges[1:]) / 2
    title = title or f'V{version} {section} — Reasoning Results'
    ax.text(left, .16, title, fontsize=11, fontweight='bold', va='center')
    ax.text(right, .16, caption, fontsize=8.7, ha='right', va='center')
    y = top
    ax.hlines(y, left, right, color='black', linewidth=1.4)
    display_header = ['Method', 'Backbone', 'Target', 'ARC-C', 'ARC-E', 'BoolQ', 'HellaSwag', 'OBQA', 'PIQA', 'SIQA', 'Winogrande', 'Average', 'Available']
    for j, text in enumerate(display_header):
        ax.text(edges[0] + .035 if j == 0 else centers[j], y + .135, text,
                fontsize=9.1, fontweight='bold', ha='left' if j == 0 else 'center', va='center')
    y += .27
    ax.hlines(y, left, right, color='black', linewidth=.8)
    previous = None
    for row, row_height in zip(rows, heights):
        kind = 'old' if 'superseded' in row[0] else ('ours' if row[0].startswith(('V15', 'GISP_2bit')) else ('dense' if row[0].startswith('Dense') else 'gisp'))
        if previous is not None and kind != previous:
            ax.hlines(y, left, right, color='black', linewidth=.65 if kind != 'old' else .5)
        for j, text in enumerate(row):
            highlighted = text.startswith('**') and text.endswith('**')
            text = text.replace('**', '')
            if j == 0:
                text = text.replace(' baseline', '')
                if 'superseded' in text:
                    text = 'INT0 (superseded mask control)'
            ax.text(edges[j] + .035 if j < 2 else centers[j], y + row_height / 2, text,
                    fontsize=9.1,
                    ha='left' if j < 2 else 'center', va='center',
                    fontweight='bold' if highlighted or (j == 0 and kind == 'ours') else 'normal')
        y += row_height
        previous = kind
    ax.hlines(y, left, right, color='black', linewidth=1.4)
    footnotes = [
        'Metric: acc_norm where available; otherwise acc. Average requires all eight tasks. — indicates unavailable. Cross-dataset evaluations are excluded.',
        'Baseline source: reference/all_results.csv (lm_eval). Baselines: Qwen3-4B-Base; project runs: Qwen3-4B. Checkpoints are not assumed identical.',
        'Target: INT1/INT2 = storage saving; GISP = pruning setting. Bold: higher score at the same target; ties are both bold.',
    ]
    if section.startswith('INT0'):
        footnotes[2] = 'INT0 target = zeroed weight fraction (BF16 storage); GISP = pruning setting. Bold: higher same-target score; ties are both bold.',
        footnotes.append('Superseded mask control: target denotes source INT2 storage saving, not the zeroed fraction. Historical results are retained separately.')
    if footnotes_override is not None:
        footnotes = footnotes_override
    for i, note in enumerate(footnotes):
        ax.text(left, y + .14 + i * .14, note, fontsize=7.8, va='center')
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, facecolor='white')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = fig.bbox
    for text in ax.texts:
        bounds = text.get_window_extent(renderer)
        assert bounds.x0 >= frame.x0 and bounds.x1 <= frame.x1, text.get_text()
        assert bounds.y0 >= frame.y0 and bounds.y1 <= frame.y1, text.get_text()
    plt.close(fig)
    return name, title


def main():
    plt.rcParams.update({'font.family': 'Liberation Serif', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
    index = ['# Reasoning results: publication-style tables', '',
             'Three-rule tables with serif type, white backgrounds and no vertical grid lines. PNG previews are rendered at 300 dpi; PDF and SVG are vector exports.', '']
    audit = []
    for version in ('15.0', '15.1'):
        source = ROOT / f'docs/reports/v{version.replace(".", "_")}_reasoning_results_horizontal.md'
        extracted = tables(source)
        assert len(extracted) == (1 if version == '15.0' else 3)
        source_text = source.read_text()
        source_text = re.sub(r'\n<!-- paper-table-image -->.*?<!-- /paper-table-image -->\n', '\n', source_text, flags=re.S)
        for section, header, rows in extracted:
            old_block = '\n'.join('| ' + ' | '.join(row) + ' |' for row in [header, ['---'] * len(header), *rows])
            rows = emphasize_winners(rows)
            new_block = '\n'.join('| ' + ' | '.join(row) + ' |' for row in [header, ['---'] * len(header), *rows])
            assert old_block in source_text
            source_text = source_text.replace(old_block, new_block, 1)
            name, title = draw(version, section, header, rows)
            relative = f'../../logs/summaries/reasoning_tables/figures/{name}'
            image_block = f'\n<!-- paper-table-image -->\n![{title}]({relative}.png)\n\n[PDF]({relative}.pdf) · [SVG]({relative}.svg)\n<!-- /paper-table-image -->\n'
            last_row = '| ' + ' | '.join(rows[-1]) + ' |'
            assert source_text.count(last_row) == 1
            source_text = source_text.replace(last_row, last_row + '\n' + image_block)
            index.extend([f'## {title}', '', f'![{title}]({relative}.png)', '',
                          f'[PNG]({relative}.png) · [PDF]({relative}.pdf) · [SVG]({relative}.svg)', ''])
            audit.append(dict(source=str(source.relative_to(ROOT)), name=name, rows=len(rows), columns=len(header),
                              table_sha256=hashlib.sha256(json.dumps([header, rows]).encode()).hexdigest()))
            print(name)
        source.write_text(source_text)
    (ROOT / 'docs/reports/v15_reasoning_tables_figures.md').write_text('\n'.join(index) + '\n')
    (OUT / 'render_manifest.json').write_text(json.dumps(audit, indent=2) + '\n')


if __name__ == '__main__':
    main()

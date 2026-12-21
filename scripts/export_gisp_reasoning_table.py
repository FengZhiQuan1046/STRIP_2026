"""Export a compact GISP versus GISP_2bit reasoning table and vector figures."""
import csv
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.export_v15_reasoning_tables import TASKS, TARGETS, metric
from scripts.render_v15_reasoning_tables import draw, emphasize_winners, plt

RUN = 'GISP_2bit_qwen3_4b_gpu0_20261219_0259'
NAME = 'gisp_vs_gisp_2bit_reasoning'


def main():
    provenance = {}

    def read(path):
        raw = (ROOT / path).read_bytes()
        provenance[str(path)] = hashlib.sha256(raw).hexdigest()
        return raw.decode()

    def row(method, model, target, values):
        assert len(values) == 8 and all(value is not None for value in values)
        return [method, model, f'{target:.0%}', *[f'{value:.2f}' for value in values],
                f'{sum(values) / 8:.2f}', '8/8']

    baseline_path = Path('reference/all_results.csv')
    baselines = [item for item in csv.DictReader(read(baseline_path).splitlines())
                 if item['eval_suite'] == 'lm_eval' and item['model'] == 'Qwen3-4B-Base'
                 and item['method'] in ('Dense', 'GISP')]
    assert len(baselines) == 5
    baselines.sort(key=lambda item: (item['method'] != 'Dense', float(item['setting'] or 0)))
    rows = [row(item['method'] + ' baseline', item['model'], float(item['setting'] or 0),
                [float(item[column]) for _, column, _ in TASKS]) for item in baselines]
    for target in TARGETS:
        values = []
        for task, _, _ in TASKS:
            path = Path('outputs/baselines/GISP_2bit/Qwen3-4B') / RUN / f'selected_{target:g}' / task / 'metrics.json'
            values.append(metric(json.loads(read(path))))
        rows.append(row('GISP_2bit', 'Qwen3-4B', target, values))
    rows = emphasize_winners(rows, contender_prefixes=('GISP_2bit',))
    header = ['Method', 'Backbone', 'Target', *[label for _, _, label in TASKS], 'Average', 'Available']
    notes = [
        'Metric: acc_norm when available; otherwise acc. Average: unweighted mean of eight tasks. Bold: higher score at the same target; ties both bold.',
        'Baselines: Qwen3-4B-Base, from reference/all_results.csv (lm_eval). GISP_2bit: Qwen3-4B. Different checkpoints are not assumed identical.',
        'Target: GISP = CSV pruning setting; GISP_2bit = selected decoder parameter fraction, not whole-model storage saving.',
        'GISP_2bit storage savings at targets 20/30/40/50%: 15.31/22.93/30.63/38.16%. No cross-dataset transfer scores are included.',
    ]
    plt.rcParams.update({'font.family': 'Liberation Serif', 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
    name, title = draw('', '', header, rows, name=NAME, title='GISP vs. GISP_2bit — Reasoning Results',
                       footnotes_override=notes, caption='Eight reasoning benchmarks · Scores (%)')
    relative = f'../../logs/summaries/reasoning_tables/figures/{name}'
    stamp = datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')
    lines = [f'# {title}', '', f'Snapshot: {stamp} (Asia/Taipei).', '',
             '| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(['---'] * len(header)) + ' |',
             *['| ' + ' | '.join(item) + ' |' for item in rows], '',
             f'![{title}]({relative}.png)', '',
             f'[PNG]({relative}.png) · [PDF]({relative}.pdf) · [SVG]({relative}.svg)', '']
    for note in notes:
        lines.extend([note, ''])
    lines.extend(['GISP_2bit uses the completed run below; the later 0310 run was superseded before calibration.', '',
                  f'[Original GISP_2bit report]({RUN}.md)', '', 'Sources:', ''])
    for source in provenance:
        lines.append(f'- [{source}](../../{source})')
    destination = ROOT / 'docs/reports/gisp_vs_gisp_2bit_reasoning_results_horizontal.md'
    destination.write_text('\n'.join(lines) + '\n')
    index = ROOT / 'docs/reports/v15_reasoning_tables_figures.md'
    text = index.read_text()
    text = re.sub(r'\n<!-- gisp-comparison -->.*?<!-- /gisp-comparison -->\n', '\n', text, flags=re.S)
    text += f'\n<!-- gisp-comparison -->\n## {title}\n\n![{title}]({relative}.png)\n\n[Markdown table]({destination.name}) · [PNG]({relative}.png) · [PDF]({relative}.pdf) · [SVG]({relative}.svg)\n<!-- /gisp-comparison -->\n'
    index.write_text(text)
    audit = ROOT / 'logs/verification/gisp_reasoning_table/source_fingerprints.json'
    audit.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text(json.dumps(dict(snapshot=stamp, rows=len(rows), columns=len(header),
                                    highlighted_score_cells=sum(value.startswith('**') for item in rows for value in item),
                                    sources=provenance), indent=2) + '\n')
    print(destination.relative_to(ROOT))
    print('Complete rows:', len(rows), '; sources:', len(provenance))


if __name__ == '__main__':
    main()

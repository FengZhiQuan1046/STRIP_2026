"""Export horizontal V15.0/V15.1 tables without cross-dataset evaluations."""
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
TASKS = [
    ('arcc', 'arc_challenge', 'ARC-C'), ('arce', 'arc_easy', 'ARC-E'),
    ('boolq', 'boolq', 'BoolQ'), ('hellaswag', 'hellaswag', 'HellaSwag'),
    ('obqa', 'openbookqa', 'OBQA'), ('piqa', 'piqa', 'PIQA'),
    ('siqa', 'siqa', 'SIQA'), ('winogrande', 'winogrande', 'Winogrande'),
]
TARGETS = [.2, .3, .4, .5]
V150 = 'v15_qwen3_4b_gpu1_20261219_012310'
GISP_RUN = 'GISP_pruning_qwen3_4b_gpu1_20261221_024109'
RUNS = [
    ('V15.1 INT2', 'Storage saving', 'stripv15_1', 'v15_1_qwen3_4b_gpu1_20261219_1358'),
    ('V15.1 INT1', 'Storage saving', 'stripv15_1_1bit', 'v15_1_1bit_qwen3_4b_gpu1_20261220_152510'),
    ('V15.1 INT0 (Zero)', 'Zeroed weight fraction', 'stripv15_1_zero', 'v15_1_zero_fraction_qwen3_4b_gpu0_20261220_155047'),
]


def metric(record):
    value = record.get('acc_norm')
    if value is None:
        value = record.get('acc')
    if value is not None:
        assert 0 <= value <= 1
        return float(value) * 100


def baseline_records(read):
    """Use the user's completed Qwen3-4B GISP run as the displayed baseline."""
    result = []
    for target in TARGETS:
        values = []; sources = []
        for task, _, _ in TASKS:
            path = Path('outputs/baselines/GISP_pruning/Qwen3-4B') / GISP_RUN / f'pruned_{target:g}' / task / 'metrics.json'
            value = metric(json.loads(read(path)))
            assert value is not None, path
            values.append(value); sources.append(path)
        result.append(dict(method='GISP baseline', model='Qwen3-4B', target=target,
                           values=values, sources=sources))
    return result


def main(baselines_only=False):
    provenance = {}

    def read(path):
        raw = (ROOT / path).read_bytes()
        provenance[str(path)] = hashlib.sha256(raw).hexdigest()
        return raw.decode()

    baseline = baseline_records(read)
    gisp_sources = [path for item in baseline for path in item['sources']]

    def row(method, model, target, values):
        present = [value for value in values if value is not None]
        average = f'{sum(present) / 8:.2f}' if len(present) == 8 else '—'
        return '| ' + ' | '.join([
            method, model, target,
            *[f'{value:.2f}' if value is not None else '—' for value in values],
            average, f'{len(present)}/8',
        ]) + ' |'

    base_rows = [row(item['method'], item['model'], f"{item['target']:.0%}", item['values'])
                 for item in baseline]
    header = ['Method', 'Backbone', 'Target',
              *[label for _, _, label in TASKS], 'Average', 'Available']
    table_header = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(['---'] * len(header)) + ' |']
    notes = [
        'Scores are percentages. Use `acc_norm` when available and `acc` otherwise, matching the CSV lm-eval metric policy. ARC-C, ARC-E, HellaSwag, OBQA and PIQA use `acc_norm`; BoolQ, SIQA and Winogrande use `acc`.',
        f'GISP baseline values come from the completed local Qwen/Qwen3-4B pruning reproduction `{GISP_RUN}`, using its saved per-task metrics.',
        'GISP and project runs use Qwen/Qwen3-4B.',
        'Targets describe different budgets: INT1/INT2 use whole-model registered storage saving; INT0 (Zero) uses the selected fraction of all model weights; GISP uses the decoder sparsity threshold of its original pruning trajectory. Equal target labels do not establish equal parameter removal or storage. GISP and INT0 zero-mask tensors remain stored in dense BF16.',
        'Average is the unweighted mean of all eight task scores, recomputed before rounding. It is left blank unless all eight results exist. `—` means unavailable, never zero. A completed target-task evaluation is included even if that model is still undergoing transfer evaluation.',
    ]
    stamp = datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')

    if baselines_only:
        replacements = {f'{item["target"]:.0%}': text for item, text in zip(baseline, base_rows)
                        if item['method'] == 'GISP baseline'}
        for version in ('15_0', '15_1'):
            dest = ROOT / f'docs/reports/v{version}_reasoning_results_horizontal.md'
            lines = [line for line in dest.read_text().splitlines()
                     if not line.startswith('| Dense baseline |')
                     and not (line.startswith('|') and 'superseded' in line.lower())
                     and not (line.startswith('- [') and ('reference/all_results.csv' in line or 'v15_1_zero_qwen3_4b_gpu0_20261220_153752' in line))]
            for i, line in enumerate(lines):
                if line.startswith('| GISP baseline |'):
                    target = [value.strip() for value in line.strip('|').split('|')][2]
                    lines[i] = replacements[target]
                elif line.startswith(('GISP and Dense baseline values', 'GISP baseline values')):
                    lines[i] = notes[1]
                elif line.startswith(('The CSV labels its backbone', 'GISP and project runs use')):
                    lines[i] = notes[2]
                elif line.startswith('Targets describe different budgets:'):
                    lines[i] = notes[3]
                elif line.startswith('Each V15.1 task cell uses only'):
                    lines[i] = 'Each V15.1 task cell uses only `model.datasets[model.task]`; all cross-dataset evaluations are excluded. Available results retain their existing snapshot. INT0 uses the parameter-fraction-matched Zero experiment. No V15.2–V15.5 rows are included.'
            text = '\n'.join(lines) + '\n'
            text = re.sub(r'\n<!-- local-gisp-baselines -->.*?<!-- /local-gisp-baselines -->\n', '\n', text, flags=re.S)
            text += '\n<!-- local-gisp-baselines -->\n' + f'GISP baseline update: {stamp}. Other method score cells retain their existing snapshot.\n\nGISP baseline sources:\n\n'
            text += '\n'.join(f'- [{path}](../../{path.as_posix()})' for path in gisp_sources)
            text += '\n<!-- /local-gisp-baselines -->\n'
            dest.write_text(text)
            print(f'{dest.relative_to(ROOT)}: local GISP baseline updated')
        audit = ROOT / 'logs/verification/v15_reasoning_tables/local_gisp_baseline_update.json'
        audit.parent.mkdir(parents=True, exist_ok=True)
        audit.write_text(json.dumps(dict(snapshot=stamp, gisp_run=GISP_RUN,
            metric_policy='acc_norm when available, else acc', other_score_cells_preserved=True,
            sources=provenance), indent=2) + '\n')
        return

    def write_report(version, groups, sources, extra):
        dest = ROOT / 'docs/reports' / f'v{version.replace(".", "_")}_reasoning_results_horizontal.md'
        lines = [f'# V{version} reasoning results with GISP baselines', '', f'Snapshot: {stamp} (Asia/Taipei).', '']
        for title, rows in groups:
            if title:
                lines.extend([f'## {title}', ''])
            lines.extend([*table_header, *base_rows, *rows, ''])
        for note in notes:
            lines.extend([note, ''])
        lines.extend([extra, '', 'Sources:', ''])
        for path in [*gisp_sources, *sources]:
            lines.append(f'- [{path}](../../{path.as_posix()})')
        dest.write_text('\n'.join(lines) + '\n')
        print(f'{dest.relative_to(ROOT)}: {len(groups)} tables')

    v150_rows = []
    v150_sources = []
    for target in TARGETS:
        values = []
        for task, _, _ in TASKS:
            path = Path('outputs/stripv15/Qwen3-4B') / f'save_{str(target).replace(".", "p")}' / V150 / task / 'metrics.json'
            values.append(metric(json.loads(read(path))))
            v150_sources.append(path)
        v150_rows.append(row('V15.0 INT2', 'Qwen3-4B', f'{target:.0%}', values))
    write_report('15.0', [('', v150_rows)], v150_sources,
                 'V15.0 uses a shared calibration model for each target, evaluated on eight tasks. These are the original shared-calibration results; no dataset-conditioned transfer rows are imported.')

    v151_groups = {'INT1': [], 'INT2': [], 'INT0 (Zero)': []}
    v151_sources = []
    for method, basis, family, run in RUNS:
        path = Path('logs/summaries') / family / 'Qwen3-4B' / run / 'status.json'
        status = json.loads(read(path))
        v151_sources.append(path)
        for target in TARGETS:
            models = [record for record in status['models'].values()
                      if abs(float(record.get('requested_savings', record.get('source_target', -1))) - target) < 1e-9]
            by_task = {record['task']: record for record in models}
            values = [metric(by_task.get(task, {}).get('datasets', {}).get(task, {})) for task, _, _ in TASKS]
            group = 'INT0 (Zero)' if 'INT0' in method else ('INT1' if 'INT1' in method else 'INT2')
            v151_groups[group].append(row(method, 'Qwen3-4B', f'{target:.0%}', values))
    write_report('15.1', list(v151_groups.items()), v151_sources,
                 'Each V15.1 task cell uses only `model.datasets[model.task]`; all cross-dataset evaluations are excluded. Available results form a snapshot. INT0 uses the parameter-fraction-matched Zero experiment. No V15.2–V15.5 rows are included.')
    audit = ROOT / 'logs/verification/v15_reasoning_tables/source_fingerprints.json'
    audit.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text(json.dumps(dict(snapshot=stamp, metric_policy='acc_norm when available, else acc',
                                    cross_dataset_rows=False, sources=provenance), indent=2) + '\n')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--baselines-only', action='store_true', help='Update GISP without refreshing other method score cells')
    main(parser.parse_args().baselines_only)

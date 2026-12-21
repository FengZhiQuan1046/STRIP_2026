"""Export horizontal V15.0/V15.1 tables without cross-dataset evaluations."""
import csv
import hashlib
import json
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
RUNS = [
    ('V15.1 INT2', 'Storage saving', 'stripv15_1', 'v15_1_qwen3_4b_gpu1_20261219_1358'),
    ('V15.1 INT1', 'Storage saving', 'stripv15_1_1bit', 'v15_1_1bit_qwen3_4b_gpu1_20261220_152510'),
    ('V15.1 INT0 (Zero)', 'Zeroed weight fraction', 'stripv15_1_zero', 'v15_1_zero_fraction_qwen3_4b_gpu0_20261220_155047'),
    ('V15.1 INT0 (superseded INT2-mask control)', 'Source INT2 saving', 'stripv15_1_zero', 'v15_1_zero_qwen3_4b_gpu0_20261220_153752'),
]


def metric(record):
    value = record.get('acc_norm')
    if value is None:
        value = record.get('acc')
    if value is not None:
        assert 0 <= value <= 1
        return float(value) * 100


def main():
    provenance = {}

    def read(path):
        raw = (ROOT / path).read_bytes()
        provenance[str(path)] = hashlib.sha256(raw).hexdigest()
        return raw.decode()

    baseline_path = Path('reference/all_results.csv')
    baseline = [row for row in csv.DictReader(read(baseline_path).splitlines())
                if row['model'] == 'Qwen3-4B-Base' and row['eval_suite'] == 'lm_eval'
                and row['method'] in ('Dense', 'GISP')]
    assert len(baseline) == 5
    baseline.sort(key=lambda row: (row['method'] != 'Dense', float(row['setting'] or 0)))

    def row(method, model, target, values):
        present = [value for value in values if value is not None]
        average = f'{sum(present) / 8:.2f}' if len(present) == 8 else '—'
        return '| ' + ' | '.join([
            method, model, target,
            *[f'{value:.2f}' if value is not None else '—' for value in values],
            average, f'{len(present)}/8',
        ]) + ' |'

    base_rows = [row(item['method'] + ' baseline', item['model'],
                     f"{float(item['setting']):.0%}" if item['setting'] else '0%',
                     [float(item[column]) if item[column] else None for _, column, _ in TASKS])
                 for item in baseline]
    header = ['Method', 'Backbone', 'Target',
              *[label for _, _, label in TASKS], 'Average', 'Available']
    table_header = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(['---'] * len(header)) + ' |']
    notes = [
        'Scores are percentages. Use `acc_norm` when available and `acc` otherwise, matching the CSV lm-eval metric policy. ARC-C, ARC-E, HellaSwag, OBQA and PIQA use `acc_norm`; BoolQ, SIQA and Winogrande use `acc`.',
        'GISP and Dense baseline values come only from `reference/all_results.csv`, filtered to `eval_suite=lm_eval`, `model=Qwen3-4B-Base` and `method` in `{Dense, GISP}`. The incompatible `mc_letter` suite is excluded. The CSV contains no V15.0/V15.1 results; those values come from the saved project metrics listed below.',
        'The CSV labels its backbone `Qwen3-4B-Base`; project runs use `Qwen/Qwen3-4B`. These are retained as different model labels. The table does not establish identical checkpoints or evaluation implementations.',
        'Targets describe different budgets: INT1/INT2 use whole-model registered storage saving; INT0 (Zero) uses the selected fraction of all model weights; GISP uses its CSV pruning setting. Equal target labels do not establish equal parameter removal or storage. INT0 denotes the zeroing ablation; its tensors remain stored in dense BF16.',
        'Average is the unweighted mean of all eight task scores, recomputed before rounding. It is left blank unless all eight results exist. `—` means unavailable, never zero. A completed target-task evaluation is included even if that model is still undergoing transfer evaluation.',
    ]
    stamp = datetime.now(ZoneInfo('Asia/Taipei')).isoformat(timespec='seconds')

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
        for path in [baseline_path, *sources]:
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
            if not models and 'superseded' in method:
                continue
            by_task = {record['task']: record for record in models}
            values = [metric(by_task.get(task, {}).get('datasets', {}).get(task, {})) for task, _, _ in TASKS]
            group = 'INT0 (Zero)' if 'INT0' in method else ('INT1' if 'INT1' in method else 'INT2')
            v151_groups[group].append(row(method, 'Qwen3-4B', f'{target:.0%}', values))
    write_report('15.1', list(v151_groups.items()), v151_sources,
                 'Each V15.1 task cell uses only `model.datasets[model.task]`; all cross-dataset evaluations are excluded. The INT1 campaign is still running, so this is a snapshot. The superseded INT2-mask Zero control is retained as a separately labeled historical experiment: its target is the source INT2 storage setting, not its actual zeroed weight fraction. The parameter-fraction-matched Zero run is the replacement experiment. No V15.2–V15.5 rows are included.')
    audit = ROOT / 'logs/verification/v15_reasoning_tables/source_fingerprints.json'
    audit.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text(json.dumps(dict(snapshot=stamp, metric_policy='acc_norm when available, else acc',
                                    cross_dataset_rows=False, sources=provenance), indent=2) + '\n')


if __name__ == '__main__':
    main()

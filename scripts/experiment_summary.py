"""Run one experiment and update its batch Markdown report using fresh artifacts only."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import quote

METRICS = {'accuracy', 'f1', 'exact_match', 'rouge1', 'rouge2', 'rougeL', 'rougeLsum',
           'bleu', 'meteor', 'pearson', 'spearmanr', 'matthews_correlation', 'pass@1'}


def flags(command):
    result = {}
    for index, item in enumerate(command):
        if item.startswith('--'):
            if '=' in item:
                key, value = item.split('=', 1)
                result[key] = value
            elif index + 1 < len(command) and not command[index + 1].startswith('--'):
                result[item] = command[index + 1]
    return result


def snapshot(directory, pattern):
    return {p: (p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns)
            for p in directory.rglob(pattern) if p.is_file()} if directory.is_dir() else {}


def numeric_metrics(value, scores):
    if not isinstance(value, dict):
        return
    for key, val in value.items():
        if key in METRICS and isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            scores[key] = max(scores.get(key, -math.inf), val)


def collect(output, logs, before_logs, before_output, *, selected_only=False):
    scores = {}
    sources = set()
    for path, signature in snapshot(logs, '*.log').items():
        if selected_only:
            continue
        old = before_logs.get(path)
        if signature == old:
            continue
        offset = old[1] if old and old[0] == signature[0] and signature[1] > old[1] else 0
        with path.open('rb') as stream:
            stream.seek(offset)
            lines = stream.read().decode('utf-8', errors='replace').splitlines()
        for line in lines:
            payload = line[line.find('{'):].strip() if '{' in line else ''
            try:
                value = json.loads(payload)
            except (ValueError, TypeError):
                try:
                    value = ast.literal_eval(payload)
                except (ValueError, SyntaxError):
                    continue
            if isinstance(value, dict) and value.get('type') == 'hyperparameters':
                continue
            if 'epoch' in line or (isinstance(value, dict) and value.get('type') == 'evaluation'):
                numeric_metrics(value, scores)
                sources.add(path)
    for path, signature in snapshot(output, '*.json').items():
        if selected_only and path.name != 'predictions.json':
            continue
        if before_output.get(path) == signature:
            continue
        if path.name not in ('predictions.json', 'metrics.json', 'eval_results.json', 'all_results.json'):
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        numeric_metrics(data, scores)
        if isinstance(data, dict) and any(k in METRICS for k in data):
            sources.add(path)
    return scores, sorted(str(p.resolve()) for p in sources)


def cell(value):
    return str(value).replace('|', '\\|').replace('\n', ' ')


def write_report(path, suite, rows):
    lines = [f'# Experiment results: {cell(suite)}', '',
             'Each row is one invocation in this batch. Scores are the best observed value for each metric independently, '
             'in native units (accuracy 0–1; no percentage conversion). Metrics may come from different evaluations. '
             'A successful process without a recorded supported metric is shown as `No metric`; no score is inferred.', '',
             '| Dataset | Version | Model | Mode | Stage | Rank | Seed | Status | Best evaluation metrics | Results |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for row in rows:
        metrics = '; '.join(f'{k}: {v:.6f}' for k, v in sorted(row['metrics'].items())) or '—'
        link = f"[output]({quote(row['output'], safe='/')})" if row['output'] else '—'
        values = [row[k] for k in ('dataset', 'version', 'model', 'mode', 'stage', 'rank', 'seed', 'status')]
        lines.append('| ' + ' | '.join(cell(v) for v in values) + f' | {metrics} | {link} |')
    lines += ['', '## Score sources', '']
    for row in rows:
        for source in row['sources']:
            lines.append(f"- {cell(row['dataset'])}: [artifact]({quote(source, safe='/')})")
    temporary = path.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(lines) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--records', required=True, type=Path)
    parser.add_argument('--suite', required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    options = flags(command)
    # Normalize before spawning/snapshotting too: older shell jobs can keep
    # supplying legacy paths, while their next task still follows the fixed rule.
    if options.get('--mode', '').startswith('stripv'):
        from types import SimpleNamespace
        project = str(Path(__file__).resolve().parents[1])
        if project not in sys.path:
            sys.path.insert(0, project)
        from core.result_paths import ROOT, model_name, normalize, relative
        spec = SimpleNamespace(mode=options['--mode'], model_name_or_path=options.get('--model_name_or_path', 'unknown'),
            task_name=options.get('--task_name', options.get('--dataset_name')), dataset_name=None,
            log_dir=options.get('--log_dir'), output_dir=options.get('--output_dir'),
            statistics_dir=options.get('--statistics_dir'), version=options.get('--version'))
        normalize(spec)
        for key in ('log_dir', 'output_dir', 'statistics_dir'):
            flag = '--' + key
            if flag not in options:
                continue
            value = getattr(spec, key)
            options[flag] = value
            for index, item in enumerate(command):
                if item == flag:
                    command[index + 1] = value
                elif item.startswith(flag + '='):
                    command[index] = flag + '=' + value
        model_dir = model_name(spec.model_name_or_path)
        if relative(args.report, ROOT / 'outputs' / spec.mode) is not None:
            args.report = ROOT / 'outputs' / spec.mode / model_dir / 'summaries' / args.report.name
        if relative(args.records, ROOT / 'logs') is not None:
            args.records = ROOT / 'logs' / 'summaries' / spec.mode / model_dir / args.records.name
    output = Path(options.get('--output_dir', '/nonexistent'))
    logs = Path(options.get('--log_dir', '/nonexistent'))
    before_logs, before_output = snapshot(logs, '*.log'), snapshot(output, '*.json')
    code = 1
    try:
        code = subprocess.call(command)
    except KeyboardInterrupt:
        code = 130
    finally:
        scores, sources = collect(output, logs, before_logs, before_output,
                                  selected_only=options.get("--mode") in {"stripv11", "stripv6_layer", "stripv6_prompt", "stripv4", "stripv5", "stripv6", "stripv7", "stripv8"})
        row = dict(dataset=options.get('--task_name', options.get('--dataset_name', '—')),
                   version=options.get('--version', os.environ.get('VERSION', '—')), model=options.get('--model_name_or_path', '—'),
                   mode=options.get('--mode', '—'), stage=options.get('--stripv3_stage', '—'),
                   rank=(f"N/A; {options.get('--prompt_num_virtual_tokens', '32')} prompt tokens"
                         if options.get('--mode') == 'stripv6_prompt' else
                         options.get('--stripv3_scale_rank', options.get('--lora_rank', '—'))),
                   seed=options.get('--seed', '—'), metrics=scores, sources=sources,
                   output=str(output.resolve()) if '--output_dir' in options else '',
                   status=f'Failed ({code})' if code else ('Completed' if scores else 'No metric'))
        args.records.parent.mkdir(parents=True, exist_ok=True)
        rows = json.loads(args.records.read_text()) if args.records.exists() else []
        rows.append(row)
        args.records.write_text(json.dumps(rows, indent=2))
        args.report.parent.mkdir(parents=True, exist_ok=True)
        write_report(args.report, args.suite, rows)
        print(f'Experiment summary: {args.report}', flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""Publish top-token JSONs and a live Markdown report for the NaNA sweep."""
import argparse
import json
from pathlib import Path
import time

from export_all_directions import save
from judge_directions import identity


MODELS = ('Qwen3-14B', 'Qwen3-8B', 'Qwen3-4B')


def read_records(path):
    if path.exists():
        with path.open() as source:
            for line in source:
                if line.endswith('\n'):
                    yield json.loads(line)


def publish_tokens(model_dir, metadata):
    directory = model_dir / 'deu_tokens'
    directory.mkdir(exist_ok=True)
    layers = []
    for source in sorted(model_dir.glob('layer_*.jsonl')):
        destination = directory / source.with_suffix('.json').name
        if not destination.exists() or destination.stat().st_mtime_ns < source.stat().st_mtime_ns:
            directions = {'positive': [], 'negative': []}
            for record in read_records(source):
                directions[record.pop('polarity')].append(record)
            expected = metadata['directions_per_layer']
            if any(len(records) != expected for records in directions.values()):
                raise ValueError(f'Incomplete {source}')
            payload = {'model': metadata['model'], 'revision': metadata['revision'],
                       'layer': int(source.stem.split('_')[1]), **directions}
            # Keep each direction on one line so layers remain practical to inspect.
            temp = destination.with_suffix('.json.tmp')
            with temp.open('w') as stream:
                stream.write(json.dumps({k: payload[k] for k in ('model', 'revision', 'layer')},
                                        ensure_ascii=False)[:-1])
                for sign, records in directions.items():
                    stream.write(f',\n  "{sign}": [\n')
                    stream.write(',\n'.join(json.dumps(item, ensure_ascii=False) for item in records))
                    stream.write('\n  ]')
                stream.write('\n}\n')
            temp.replace(destination)
        layers.append(destination.name)
    save(directory / 'index.json', {
        'model': metadata['model'], 'revision': metadata['revision'],
        'top_tokens_per_sign': metadata['top_tokens'], 'layers': layers,
        'total_layers': metadata['layers'], 'projection': metadata['projection'],
        'score_definition': {'positive': 'lm_head[token] dot u',
                             'negative': '-lm_head[token] dot u'},
    })
    return len(layers)


def render(root, destination=None):
    lines = [
        '# NaNA interpretable directions in Qwen3', '',
        'This run compares the official Qwen3-14B, 8B, and 4B checkpoints. The requested 13B slot uses the project’s existing official 14B checkpoint.',
        '[Official Qwen3 models](https://huggingface.co/collections/Qwen/qwen3)', '',
        'Each MLP down projection is decomposed with FP32 SVD. Both signs of each DEU effector vector are projected through the LM head, '
        'and the 20 highest-scoring tokens per sign are retained. GPT-4o-mini rates semantic coherence per sign. Only High counts as interpretable.',
        '[NaNA paper](https://proceedings.mlr.press/v306/xue26a.html)', '',
        'The signed fraction uses both signs as individual directions. The DEU fraction counts a singular component once when either sign is rated High. '
        'Signs depend on the SVD basis. Fractions are shown once all directions in a model have been rated.', '',
        '| Model | Exported layers | Rated / total directions | Positive High | Negative High | Signed fraction | DEU fraction |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    links = []
    complete_models = 0
    for name in MODELS:
        model_dir = root / name
        meta_path = model_dir / 'metadata.json'
        if not meta_path.exists():
            lines.append(f'| {name} | Awaiting projections | — | — | — | — | — |')
            continue
        meta = json.loads(meta_path.read_text())
        layers = (publish_tokens(model_dir, meta) if destination is None else
                  len(list((model_dir / 'deu_tokens').glob('layer_*.json'))))
        judgments = {identity(item): item for item in read_records(model_dir / 'judgments.jsonl')}
        high = {key for key, item in judgments.items() if item['score'] == 'High'}
        positive = sum(sign == 'positive' for _, _, sign in high)
        either = len({(layer, component) for layer, component, _ in high})
        total = meta['total_subspaces']
        complete = layers == meta['layers'] and len(judgments) == 2 * total
        complete_models += complete
        signed_ratio = f'{len(high) / (2 * total):.2%}' if complete else 'Incomplete'
        unit_ratio = f'{either / total:.2%}' if complete else 'Incomplete'
        lines.append(f'| {name} | {layers}/{meta["layers"]} | {len(judgments):,} / {2 * total:,} | '
                     f'{positive:,} | {len(high) - positive:,} | {signed_ratio} | {unit_ratio} |')
        links.append(f'- [{name} positive and negative DEU token JSON index]({name}/deu_tokens/index.json)')
    lines.extend(['', '## Data files', '', *links, '',
                  'Layer JSONs group tokens by sign and retain component IDs, singular values, token IDs, token strings, and projection scores. '
                  'Negative-side scores use the negated direction. Ratings and concept labels are in each model’s `judgments.jsonl` '
                  'and can be joined by layer, component, and sign.'])
    summary = root / 'interpretability_summary.csv'
    if summary.exists():
        lines.extend(['', '[Layerwise statistics (CSV)](interpretability_summary.csv)'])
    state_path = root / 'judge_status.json'
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state['state'] == 'failed':
            lines.extend(['', f'Rating stopped with error `{state["error"]}`.'])
    destination = destination if destination is not None else root / 'report.md'
    temp = destination.with_suffix('.md.tmp')
    temp.write_text('\n'.join(lines) + '\n')
    temp.replace(destination)
    return complete_models == len(MODELS)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).parent / 'results/interpretable_directions')
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--output', type=Path, help='Write only an alternate Markdown report, without publishing token files')
    args = parser.parse_args()
    while not render(args.root,args.output) and args.watch:
        time.sleep(60)


if __name__ == '__main__':
    main()

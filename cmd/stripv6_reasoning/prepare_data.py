"""Export the unmodified datasets registered in run_reasoning to native JSONL."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from datasets import load_dataset
from run_reasoning import task_to_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('tasks', nargs='+')
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for task in args.tasks:
        repository, subset, train, evaluation, label = task_to_info[task]
        dataset = load_dataset(repository, subset, cache_dir=args.cache)
        row = dict(repository=repository, subset=subset, label_column=label, splits={})
        for split, suffix in ((train, 'train'), (evaluation, 'eval')):
            data = dataset[split]
            if any(value is None or str(value) in {'', '-1'} for value in data[label]):
                raise ValueError(f'{task}/{split}: missing evaluation/training labels')
            path = args.directory / f'{task}-{suffix}.jsonl'
            data.to_json(str(path))
            row['splits'][suffix] = dict(split=split, samples=len(data), fingerprint=data._fingerprint,
                                         path=str(path.resolve()))
            print(f'{task}/{split}: {len(data)} rows; original columns={data.column_names}', flush=True)
        manifest[task] = row
        (args.directory / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()

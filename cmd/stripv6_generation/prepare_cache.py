"""Cache the native NLG datasets before launching offline STRIPv6 training."""
import argparse
import json
from pathlib import Path
from datasets import load_dataset

SOURCES = {
    'natural_question': ('google-research-datasets/nq_open', 'nq_open'),
    'gsm8k': ('openai/gsm8k', 'main'),
    'mbpp': ('google-research-datasets/mbpp', 'full'),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('tasks', nargs='+', choices=list(SOURCES))
    args = parser.parse_args()
    manifest = {}
    for task in args.tasks:
        repository, subset = SOURCES[task]
        dataset = load_dataset(repository, subset, cache_dir=args.cache)
        manifest[task] = dict(repository=repository, subset=subset,
                              splits={key: dict(rows=len(rows), fingerprint=rows._fingerprint)
                                      for key, rows in dataset.items()})
        print(task, manifest[task], flush=True)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()

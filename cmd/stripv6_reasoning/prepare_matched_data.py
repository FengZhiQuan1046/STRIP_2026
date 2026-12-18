"""Prepare the exact local input protocol used by the preliminary comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from datasets import load_dataset
from data_processing.task_data import format_example
from data_processing.reasoning_prompt_data import label_spec

EXPECTED = dict(arcc=1172, arce=2376, boolq=3270, hellaswag=10042, obqa=500,
                piqa=1838, siqa=1954, winogrande=1267)


def fingerprint(rows):
    digest = hashlib.sha256()
    for index, row in enumerate(rows):
        digest.update(json.dumps([index, row['prompt'], row['response']], ensure_ascii=False,
                                 separators=(',', ':')).encode())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('tasks', nargs='+')
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for task in args.tasks:
        splits = {}
        datasets = {}
        for role in ('train', 'eval'):
            source = ROOT / 'data/stripv3' / task / f'{role}.jsonl'
            path = args.directory / f'{task}-{role}.jsonl'
            if task == 'siqa' and role == 'eval':
                raw = load_dataset('lighteval/siqa', split='validation', cache_dir=str(ROOT / 'cache'))
                rows = []
                for index, row in enumerate(raw):
                    prompt, response = format_example(row, task)
                    rows.append(dict(id=f'siqa-validation-{index}', prompt=prompt, response=response))
                path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
                source = 'lighteval/siqa:validation (all rows, duplicates retained)'
            else:
                shutil.copyfile(source, path)
                rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            if role == 'eval' and len(rows) != EXPECTED[task]:
                raise ValueError(f'{task}: {len(rows)} != {EXPECTED[task]} evaluation rows')
            split = 'train' if role == 'train' else ('test' if task in ('arcc','arce','obqa') else 'validation')
            splits[role] = dict(source=str(source), path=str(path.resolve()), split=split,
                                samples=len(rows), fingerprint=fingerprint(rows))
            datasets['train' if role == 'train' else split] = rows
        # The same label checks used by the native entry point, without tokenization.
        from datasets import Dataset
        num_labels, mapping = label_spec({k: Dataset.from_list(v) for k,v in datasets.items()}, task)
        manifest[task] = dict(input_format='prompt_response', num_labels=num_labels,
                              label_to_id=mapping, splits=splits)
        print(f'{task}: train={splits["train"]["samples"]}; complete eval={splits["eval"]["samples"]}', flush=True)
    (args.directory / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    destination = ROOT / 'outputs/stripv6/qwen3_4b_matched_data_manifest.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.directory / 'manifest.json', destination)


if __name__ == '__main__':
    main()

"""Materialize canonical train and evaluation rows from local Arrow caches."""
import json
from pathlib import Path
import sys

from datasets import Dataset

from methods.stripv3.stripv3_data import canonical
from data_processing.task_data import format_example


SOURCES = {
    'natural_question': ('google-research-datasets___nq_open/nq_open', 'nq_open', 'validation'),
    'gsm8k': ('openai___gsm8k/main', 'gsm8k', 'test'),
    'mbpp': ('google-research-datasets___mbpp/full', 'mbpp', 'test'),
}


def read_split(cache, task, split):
    directory, stem, _ = SOURCES[task]
    files = sorted((cache / directory).glob(f'*/*/{stem}-{split}.arrow'))
    if len(files) != 1:
        raise ValueError(f'Expected one cached {task}/{split} split, got {files}')
    rows = {}
    for raw in Dataset.from_file(str(files[0])):
        if task == 'natural_question':
            prompt = f"Question: {raw['question']}\nAnswer:"
            aliases = [answer.strip() for answer in raw['answer'] if answer.strip()]
            response = aliases[0] if aliases else ''
        else:
            prompt, response = format_example(raw, task)
            aliases = [response]
        if not prompt.strip() or not response.strip():
            continue
        key = canonical(prompt)
        if task == 'mbpp':
            tests = '\n'.join(raw['test_list'])
            setup = raw.get('test_setup_code', '').strip()
            if setup:
                tests = setup + '\n' + tests
            prompt = (f'Write Python code for the following task. Return only the code.\n\n'
                      f'{prompt.strip()}\n\nTests:\n{tests}\n\nPython code:\n')
            response = response.replace('\r\n', '\n').replace('\r', '\n')
            aliases = [response]
        if key in rows:
            rows[key]['aliases'] = list(dict.fromkeys(rows[key]['aliases'] + aliases))
        else:
            rows[key] = dict(prompt=prompt, response=response, aliases=aliases)
    return rows


def main():
    cache, destination = map(Path, sys.argv[1:3])
    task = sys.argv[3]
    eval_split = SOURCES[task][2]
    evaluation = read_split(cache, task, eval_split)
    training = read_split(cache, task, 'train')
    for key in evaluation:
        training.pop(key, None)
    for filename, rows in [('train', training), ('eval', evaluation)]:
        with (destination / f'{filename}.jsonl').open('w') as stream:
            for row in rows.values():
                stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'{task}: {len(training)} train, {len(evaluation)} {eval_split}', flush=True)


if __name__ == '__main__':
    main()

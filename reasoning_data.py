"""FisherMoE reasoning datasets, deterministic class labels, and tokenization."""
from types import SimpleNamespace
from preprocess_functions import (
    data_to_sequence_arc, data_to_sequence_classification,
    data_to_sequence_four_choices, data_to_sequence_three_choices,
    data_to_sequence_two_choices,
)

task_to_keys = {
    'hellaswag': ('ctx', 'endings'), 'obqa': ('question_stem', 'choices'),
    'arcc': ('question', 'choices'), 'arce': ('question', 'choices'),
    'piqa': ('goal', 'sol1', 'sol2'), 'winogrande': ('sentence', 'option1', 'option2'),
    'siqa': ('question', 'context'), 'boolq': ('passage', 'question'),
}
# Same dataset IDs, subsets and evaluation splits as FisherMoE.
task_to_info = {
    'hellaswag': ('AlekseyKorshuk/hellaswag', None, 'train', 'validation', 'label'),
    'obqa': ('allenai/openbookqa', 'main', 'train', 'test', 'answerKey'),
    'arcc': ('ibragim-bad/arc_challenge', None, 'train', 'test', 'answerKey'),
    'arce': ('ibragim-bad/arc_easy', None, 'train', 'test', 'answerKey'),
    'piqa': ('Narpear/piqa', None, 'train', 'validation', 'label'),
    'winogrande': ('jaypyon/Winogrande', None, 'train', 'validation', 'answer'),
    'siqa': ('lighteval/siqa', None, 'train', 'validation', 'label'),
    'boolq': ('google/boolq', None, 'train', 'validation', 'answer'),
}


def format_classification(row, task):
    """Local canonical rows use text/label; benchmark rows use original schemas."""
    if 'text' in row and 'label' in row:
        label = int(row['label'])
        if label < 0:
            raise ValueError('Classification requires non-negative, zero-based labels')
        return row['text'], label
    examples = {k: [v] for k,v in row.items()}
    args = SimpleNamespace(task_name=task)
    keys = task_to_keys[task]
    if task in ('arcc', 'arce'):
        sentences, labels = data_to_sequence_arc(examples, *keys, label_key='answerKey', args=args)
        label = labels[0]
    elif task in ('obqa', 'hellaswag'):
        sentences = data_to_sequence_four_choices(examples, *keys, args=args)
        label = (list(row['choices']['label']).index(str(row['answerKey']))
                 if task == 'obqa' else int(row['label']))
    elif task == 'siqa':
        sentences = data_to_sequence_three_choices(examples, *keys, args=args)
        label = int(row['label']) - 1
    elif task in ('piqa', 'winogrande'):
        sentences = data_to_sequence_two_choices(examples, *keys, args=args)
        label = int(row['answer']) - 1 if task == 'winogrande' else int(row['label'])
    else:
        sentences = data_to_sequence_classification(examples, *keys, args=args)
        label = int(row['answer'])
    if label < 0:
        raise ValueError(f'{task} contains hidden or invalid labels')
    return sentences[0][0], label


def load_raw_datasets(args):
    from datasets import load_dataset
    if args.train_file or args.validation_file:
        if args.action == 'train' and not (args.train_file and args.validation_file):
            raise ValueError('Local training requires both --train_file and --validation_file')
        def read_file(filename):
            extension = 'csv' if filename.endswith('.csv') else 'json'
            return load_dataset(extension, data_files=filename, split='train', cache_dir=args.cache_dir)
        train = read_file(args.train_file) if args.train_file else None
        evaluation = read_file(args.validation_file) if args.validation_file else None
        if evaluation is None:
            raise ValueError('Provide --validation_file for local evaluation')
    else:
        path, config, train_split, eval_split, _ = task_to_info[args.task_name]
        path = args.dataset_name or path
        config = args.dataset_config if args.dataset_config is not None else config
        raw = load_dataset(path, config, cache_dir=args.cache_dir)
        train = raw[args.train_split or train_split] if args.action == 'train' else None
        evaluation = raw[args.eval_split or eval_split]
    if train is not None and args.max_train_samples:
        train = train.select(range(min(len(train), args.max_train_samples)))
    if args.max_eval_samples:
        evaluation = evaluation.select(range(min(len(evaluation), args.max_eval_samples)))
    if not len(evaluation) or (train is not None and not len(train)):
        raise ValueError('Training and evaluation datasets must be non-empty')
    return train, evaluation


def prepare_datasets(train, evaluation, tokenizer, args):
    from datasets import Dataset
    def convert(data):
        if data is None:
            return None, 0
        rows = []
        for row in data:
            text, label = format_classification(row, args.task_name)
            rows.append({'text': text, 'label': label})
        largest_label = max(row['label'] for row in rows)
        def encode(batch):
            result = tokenizer(batch['text'], max_length=args.max_length, truncation=True,
                               padding='max_length' if args.pad_to_max_length else False)
            result['labels'] = batch['label']
            return result
        encoded = Dataset.from_list(rows).map(encode, batched=True, remove_columns=['text','label'])
        return encoded, largest_label + 1
    train, train_classes = convert(train)
    evaluation, eval_classes = convert(evaluation)
    minimum = {'boolq':2, 'piqa':2, 'winogrande':2, 'siqa':3,
               'obqa':4, 'hellaswag':4, 'arcc':4, 'arce':4}[args.task_name]
    return train, evaluation, max(minimum, train_classes, eval_classes)

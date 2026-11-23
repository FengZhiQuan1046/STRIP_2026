"""Causal LoRA training and autoregressive evaluation for STRIPv4."""
import ast
import math
import string
import re
from decimal import Decimal

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler, set_seed
from tqdm.auto import tqdm

import fisher_runtime
import stripv4_runtime
from stripv3_data import canonical, check_disjoint, get_rows, read_json, tokenize


def final_answer(text):
    numbers = re.findall(r'-?(?:\d[\d,]*)(?:\.\d+)?', text.rsplit('####', 1)[-1])
    return Decimal(numbers[-1].replace(',', '')) if numbers else None


METRICS = {
    'natural_question': 'normalized_answer_exact_match',
    'gsm8k': 'numeric_final_answer_exact_match',
    'mbpp': 'python_ast_exact_match',
}


def normalize_answer(text):
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def python_ast(text):
    fenced = re.search(r'```(?:python)?[ \t]*\n(.*?)```', text, re.DOTALL)
    try:
        return ast.dump(ast.parse((fenced[1] if fenced else text).strip()))
    except (SyntaxError, ValueError, RecursionError):
        return None


def score_answer(task, text, gold, aliases):
    if task == 'gsm8k':
        answer, target = final_answer(text), final_answer(gold)
        return str(answer) if answer is not None else None, target is not None and answer == target
    if task == 'natural_question':
        answer = normalize_answer(text.strip().splitlines()[0]) if text.strip() else ''
        return answer, bool(answer) and answer in {normalize_answer(ref) for ref in aliases}
    answer, target = python_ast(text), python_ast(gold)
    return None, target is not None and answer == target


class GenerationEvaluator:
    def __init__(self, tokenizer, args):
        self.tokenizer = tokenizer
        self.args = args

    @torch.no_grad()
    def __call__(self, model, loader, device, reference=None):
        rows = []
        for batch in loader:
            input_ids, mask = (batch[key].to(device) for key in ('input_ids', 'attention_mask'))
            output = model.generate(input_ids=input_ids, attention_mask=mask, do_sample=False,
                                    num_beams=1, max_new_tokens=self.args.max_new_tokens,
                                    pad_token_id=self.tokenizer.pad_token_id)
            texts = self.tokenizer.batch_decode(output[:, input_ids.shape[1]:], skip_special_tokens=True)
            for identity, text, gold, aliases in zip(batch['id'], texts, batch['response'], batch['aliases']):
                label, correct = score_answer(self.args.dataset_name, text, gold, aliases)
                rows.append(dict(id=identity, prediction=text, reference=gold,
                                 predicted_label=label, references=aliases, correct=correct))
        return dict(accuracy=sum(row['correct'] for row in rows) / len(rows), samples=len(rows)), (rows, None)


def make_loader(rows, tokenizer, args, *, training=False):
    examples = tokenize(rows, tokenizer, args.max_source_length, args.max_target_length, labeled=training)
    for example, row in zip(examples, rows):
        example['response'] = row['response']
        example['aliases'] = row.get('aliases', [row['response']])

    def collate(items):
        width = max(len(item['input_ids']) for item in items)
        ids = torch.full((len(items), width), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        labels = torch.full_like(ids, -100)
        for index, item in enumerate(items):
            length = len(item['input_ids'])
            span = slice(0, length) if training else slice(width - length, width)
            ids[index, span] = item['input_ids']
            mask[index, span] = 1
            if training:
                labels[index, span] = item['labels']
        batch = dict(input_ids=ids, attention_mask=mask)
        if training:
            batch['labels'] = labels
        else:
            batch.update(id=[item['id'] for item in items], response=[item['response'] for item in items],
                         aliases=[item['aliases'] for item in items])
        return batch

    return DataLoader(examples, shuffle=training, collate_fn=collate,
                      batch_size=args.per_device_train_batch_size if training else args.per_device_eval_batch_size)


def run(args):
    stripv4_runtime.prepare(args)
    if args.dataset_name not in METRICS or args.push_to_hub:
        raise ValueError('STRIPv4 generation supports Natural Questions Open, GSM8K, and MBPP without hub publishing')
    args.task_name = args.dataset_name
    if min(args.eval_steps, args.max_new_tokens, args.gradient_accumulation_steps) < 1:
        raise ValueError('Evaluation, decoding, and accumulation steps must be positive')
    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps)
    if accelerator.num_processes != 1:
        raise ValueError('STRIPv4 generation requires one process')
    set_seed(args.seed)
    logger = stripv4_runtime.make_logger(args)
    stripv4_runtime.log_record(logger, 'hyperparameters', evaluation_metric=METRICS[args.dataset_name], **vars(args))

    training = get_rows(args, 'fit')[:args.max_train_samples]
    evaluation = get_rows(args, 'eval')[:args.max_eval_samples]
    if args.dataset_name == 'natural_question':
        if not args.train_file or not args.validation_file:
            raise ValueError('Natural Questions Open requires local splits prepared by the launcher')
        for path, pool in ((args.train_file, training), (args.validation_file, evaluation)):
            aliases = {canonical(row['prompt']): row['aliases'] for row in read_json(path)}
            for row in pool:
                row['aliases'] = aliases[row['id']]
    guide_size = args.stripv4_guide_samples
    boundary = guide_size + args.stripv4_search_samples
    if len(training) <= boundary or not evaluation:
        raise ValueError('Need nonempty fit, guide, search, and evaluation splits')
    order = torch.randperm(len(training), generator=torch.Generator().manual_seed(args.seed)).tolist()
    rows = [training[index] for index in order]
    pools = dict(guide=rows[:guide_size], search=rows[guide_size:boundary], fit=rows[boundary:], evaluation=evaluation)
    check_disjoint(pools)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, cache_dir=args.cache_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, cache_dir=args.cache_dir,
                                                torch_dtype=getattr(torch, args.torch_dtype))
    model = fisher_runtime.install(model, args).to(accelerator.device)
    model.config.pad_token_id = tokenizer.pad_token_id
    evaluator = GenerationEvaluator(tokenizer, args)
    guide = make_loader(pools['guide'], tokenizer, args)
    search = make_loader(pools['search'], tokenizer, args)
    official = make_loader(pools['evaluation'], tokenizer, args)
    if not args.adapter_path:
        fit = make_loader(pools['fit'], tokenizer, args, training=True)
        updates_per_epoch = math.ceil(len(fit) / args.gradient_accumulation_steps)
        steps = args.max_train_steps or updates_per_epoch * args.num_train_epochs
        if steps < 1:
            raise ValueError('Need at least one training step')
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                      lr=args.learning_rate, weight_decay=args.weight_decay)
        scheduler = get_scheduler(args.lr_scheduler_type, optimizer, args.num_warmup_steps, steps)
        model, optimizer, fit, scheduler = accelerator.prepare(model, optimizer, fit, scheduler)
        step = 0
        model.train()
        with tqdm(total=steps, desc='STRIPv4 generation LoRA', unit='step') as progress:
            for _ in range(math.ceil(steps / updates_per_epoch)):
                for batch in fit:
                    with accelerator.accumulate(model):
                        accelerator.backward(model(**batch, use_cache=False).loss)
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()
                    if accelerator.sync_gradients:
                        step += 1
                        progress.update()
                        if step % args.eval_steps == 0 or step == steps:
                            model.eval()
                            score, _ = evaluator(model, official, accelerator.device)
                            stripv4_runtime.log_record(logger, 'evaluation', phase='fit', step=step, **score)
                            model.train()
                        if step == steps:
                            break
                if step == steps:
                    break

    stripv4_runtime.run(accelerator.unwrap_model(model), guide, official, args, logger,
                        search_loader=search, evaluator=evaluator, generation=True,
                        accuracy_label=METRICS[args.dataset_name].replace("_", " ").capitalize())

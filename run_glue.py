# coding=utf-8
# Copyright 2021 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
""" Finetuning a 🤗 Transformers model for sequence classification on GLUE."""
import argparse
import core.fisher_runtime as runtime
import logging
import math
import os
import re
import random
import numpy as np
import torch

import datasets
from datasets import load_dataset
import evaluate
from torch.utils.data.dataloader import DataLoader
from tqdm.auto import tqdm
from models import modeling_llama, modeling_mistral, modeling_qwen2
from core.tools import get_logger
import transformers
from accelerate import Accelerator
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
    AutoTokenizer,
    DataCollatorWithPadding,
    PretrainedConfig,
    SchedulerType,
    default_data_collator,
    get_scheduler,
    set_seed,
)
from torch.optim import AdamW
from models import (
    # modeling_llama_original,
    # modeling_llama_sine,
    configuration_llama,
    configuration_mistral,
    configuration_qwen2
)
from data_processing.preprocess_functions import data_to_sequence_arc, data_to_sequence_classification, data_to_sequence_four_choices, data_to_sequence_three_choices, data_to_sequence_two_choices
# from transformers import LlamaForSequenceClassification as LFC_B
import peft
import json
from plot.plot import (
    draw_loss
)

import time
from multiprocessing import Pool
logger = logging.getLogger(__name__)

from data_processing.task_data import GLUE
from models import lora_layer, lora_moe_layer

task_to_keys = GLUE
task_to_info = {name: ('glue', name, 'train', 'validation_matched' if name == 'mnli' else 'validation', 'label') for name in GLUE}
metrics = {name: ('pearson' if name == 'stsb' else 'matthews_correlation' if name == 'cola' else 'accuracy') for name in GLUE}

mode_mapping = {'lora': 'LORA', 'molora': 'MOLORA'}
package_mapping = {'lora': lora_layer, 'molora': lora_moe_layer}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Finetune a transformers model on a text classification task")
    parser.add_argument(
        "--version",
        type=str,
        default="",
        help="A special token to separate different versions of results.",
    )
    parser.add_argument(
        "--task_name",
        type=str,
        default=None,
        help="The name of the glue task to train on.",
        choices=list(task_to_keys.keys()),
    )
    parser.add_argument(
        "--baseline",
        type=str,
    )
    parser.add_argument(
        "--eval_steps", type=int, default=2000, help=""
    )
    parser.add_argument(
        "--mode", type=str, default="default"
    )
    parser.add_argument(
        "--train_file", type=str, default=None, help="A csv or a json file containing the training data."
    )
    parser.add_argument(
        "--validation_file", type=str, default=None, help="A csv or a json file containing the validation data."
    )
    parser.add_argument(
        "--log_dir", type=str, default=None, help="A dir to store log files."
    )
    parser.add_argument(
        "--output_dir", type=str, default=None, help="A dir to store log intermediate outputs."
    )
    parser.add_argument(
        "--scores_dir", type=str, default=None, help="A dir to store score files."
    )
    parser.add_argument(
        "--statistics_dir", type=str, default=None, help="A dir to store statistics files."
    )
    parser.add_argument(
        "--cache_dir", type=str, default=None, help="A dir to store models/datasets from huggingface."
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help=(
            "The maximum total input sequence length after tokenization. Sequences longer than this will be truncated,"
            " sequences shorter will be padded if `--pad_to_max_lengh` is passed."
        ),
    )
    parser.add_argument(
        "--pad_to_max_length",
        action="store_true",
        help="If passed, pad all samples to `max_length`. Otherwise, dynamic padding is used.",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
        required=True,
    )
    parser.add_argument(
        "--use_slow_tokenizer",
        action="store_true",
        help="If passed, will use a slow tokenizer (not backed by the 🤗 Tokenizers library).",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=8,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--data_rank",
        type=int,
        default=16,
        help="Data rank.",
    )
    parser.add_argument(
        "--data_num",
        type=int,
        default=320,
        help="Data steps.",
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=32,
        help="LoRA rank.",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=16,
        help="LoRA alpha.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--learning_rate_router",
        type=float,
        default=5e-8,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay to use.")
    parser.add_argument("--num_train_epochs", type=int, default=3, help="Total number of training epochs to perform.")
    parser.add_argument("--num_experts", type=int, default=8, help="Number of experts.")
    parser.add_argument("--topk", type=int, default=None, help="Top k experts.")
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform. If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="linear",
        help="The scheduler type to use.",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
    )
    parser.add_argument(
        "--num_warmup_steps", type=int, default=0, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument("--experiment_group", type=int, default=None)
    parser.add_argument("--expert_scaling", type=float, default=1.0)
    # parser.add_argument("--output_dir", type=str, default=None, help="Where to store the final model.")
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument("--time", type=int)
    runtime.add_arguments(parser)
    args = runtime.prepare(parser.parse_args(argv))

    # Sanity checks
    if args.task_name is None and args.train_file is None and args.validation_file is None:
        raise ValueError("Need either a task name or a training/validation file.")
    else:
        if args.train_file is not None:
            extension = args.train_file.split(".")[-1]
            assert extension in ["csv", "json", "jsonl"], "`train_file` should be a csv or a json file."
        if args.validation_file is not None:
            extension = args.validation_file.split(".")[-1]
            assert extension in ["csv", "json", "jsonl"], "`validation_file` should be a csv or a json file."

    # if args.output_dir is not None:
    #     os.makedirs(args.output_dir, exist_ok=True)

    return args
# VR_idx = 0
def find_all_indices(lst, target):
    # print(VR_idx)
    return [index for index, value in enumerate(lst) if value == target]

statistics = []
def get_aux_loss(model, adapter_name="default") -> torch.Tensor:
        model_loss = torch.tensor(0, dtype=torch.float).to(model.device)
        counter = 0
        max_losses = []
        avg_losses = []
        for name, module in model.named_modules():
            if hasattr(module, "layer_loss") and module.layer_loss != 0.0:
                # print(name)
                # counter += 1
                layer_loss = module.layer_loss * 1e-3
                max_losses.append(module.max_similarity)
                avg_losses.append(module.avg_similarity)
                model_loss += layer_loss
        # statistics["max aux loss:"].append(sum(max_losses)/len(max_losses))
        # statistics["avg aux loss:"].append(sum(avg_losses)/len(avg_losses))
        # print("max aux loss:", sum(max_losses)/len(max_losses))
        # print("avg aux loss:", sum(avg_losses)/len(avg_losses))
        return model_loss

def get_experts_count(model, adapter_name="default") -> torch.Tensor:
        count = {}
        for name, module in model.named_modules():
            if name.endswith('moe_layer'):
                count[name] = module[adapter_name].selected_experts_count
        return count

def main(argv=None):
    args = parse_args(argv)
    if args.mode == "stripv3":
        raise ValueError("STRIPv3 is causal-LM generation only; use run_generation.py or run_code.py")
    save_file_name = f"{args.task_name}_{args.experiment_group if 'max' in args.mode else ''}_{args.expert_scaling if 'max' in args.mode else ''}_{args.model_name_or_path.split('/')[-1]}_{args.mode}_r{args.lora_rank}_alpha{args.lora_alpha}_experts{args.num_experts}_topk{args.topk}_seed{args.seed}_data{args.data_num}_{args.version}"
    logger = get_logger(save_file_name, args.log_dir)
    # Initialize the accelerator. We will let the accelerator handle device placement for us in this example.
    accelerator = Accelerator()
    
    logger.info(accelerator.state)
    # nlp_parser = NLPParser(device="cuda")

    logger.setLevel(logging.INFO if accelerator.is_local_main_process else logging.ERROR)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()
    # print(task_to_info[args.task_name])
    # exit()
    raw_datasets = (runtime.local_data(args, task_to_info[args.task_name][2], task_to_info[args.task_name][3])
                    if args.train_file else load_dataset(task_to_info[args.task_name][0], task_to_info[args.task_name][1], cache_dir=args.cache_dir))
    
    
    num_labels = 1 if args.task_name == 'stsb' else 3 if args.task_name == 'mnli' else 2
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=not args.use_slow_tokenizer)

    if tokenizer.pad_token == None:
        # tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        # model.resize_token_embeddings(len(tokenizer))
        tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token
    # Preprocessing the datasets
    
    def preprocess_function(examples):
        result = tokenizer(*(examples[k] for k in task_to_keys[args.task_name]),
                           max_length=args.max_length, padding=False, truncation=True)
        result['labels'] = examples['label']
        return result

    processed_datasets = raw_datasets.map(
        preprocess_function, batched=True, remove_columns=raw_datasets[task_to_info[args.task_name][3]].column_names
    )
    
    start = time.time()
    config = AutoConfig.from_pretrained(args.model_name_or_path, num_labels=num_labels)
    factories = {'llama': modeling_llama.LlamaForSequenceClassification,
                 'qwen2': modeling_qwen2.Qwen2ForSequenceClassification,
                 'mistral': modeling_mistral.MistralForSequenceClassification}
    factory = factories.get(config.model_type, AutoModelForSequenceClassification)
    model = factory.from_pretrained(args.model_name_or_path, config=config)
    model = model.to(accelerator.device)
    lora_rank = args.lora_rank
    lora_alpha = args.lora_alpha
    model = runtime.install(model, args)

    time_used = time.time() - start
    num_param = 0

    for name, param in model.named_parameters():
        if param.requires_grad:
            sub_num_param = 1
            for dim in param.shape:
                sub_num_param *= dim  
            num_param += sub_num_param
    logger.info("Number of Trainable Parameters: %d"%(int(num_param))) 
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(dtype=getattr(torch, args.torch_dtype))

    train_dataset = processed_datasets[task_to_info[args.task_name][2]]
    eval_dataset_name = task_to_info[args.task_name][3]
    eval_dataset = processed_datasets[eval_dataset_name]

    if args.action == 'predict':
        loader = DataLoader(eval_dataset, batch_size=args.per_device_eval_batch_size,
                            collate_fn=DataCollatorWithPadding(tokenizer))
        predictions = []
        model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = {k:v.to(accelerator.device) for k,v in batch.items()}
                logits = model(**batch).logits
                predictions.extend((logits.squeeze(-1) if args.task_name == 'stsb' else logits.argmax(-1)).cpu().tolist())
        if accelerator.is_main_process:
            with open(os.path.join(args.output_dir, 'predictions.json'), 'w') as f:
                json.dump(predictions, f)
        return

    # Log a few random samples from the training set:
    # for index in random.sample(range(len(train_dataset)), 3):
    #     logger.info(f"Sample {index} of the training set: {train_dataset[index]}.")

    # DataLoaders creation:
    if args.pad_to_max_length:
        data_collator = default_data_collator
    else:
        data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=None)

    train_dataloader = DataLoader(
        train_dataset, shuffle=True, collate_fn=data_collator, batch_size=args.per_device_train_batch_size
    )
    eval_dataloader = DataLoader(eval_dataset, collate_fn=data_collator, batch_size=args.per_device_eval_batch_size)
    
    # Optimizer
    # Split weights in two groups, one with weight decay and the other not.
    no_decay = ["bias", "LayerNorm.weight"]
    if args.mode == "lora":
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": args.weight_decay,
                "lr": args.learning_rate
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
                "lr": args.learning_rate
            },
        ]
    else:
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay) and "rout" not in n],
                "weight_decay": args.weight_decay,
                "lr": args.learning_rate
            },
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay) and "rout" in n],
                "weight_decay": args.weight_decay,
                "lr": args.learning_rate_router
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
                "lr": args.learning_rate
            },
        ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

    model = model.to(accelerator.device)
    
    # Prepare everything with our `accelerator`.
    model, optimizer, train_dataloader, eval_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader
    )
    


    # Scheduler and math around the number of training steps.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    else:
        args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    # Get the metric function
    if args.task_name is not None:
        metric = runtime.GlueMetric(args.task_name)

    logger.info(f"Initialization time: {time_used} seconds.")
    # Train!
    total_batch_size = args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    logger.info(f"Run {args.time} hours.")
    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.per_device_train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    # exit()
    completed_steps = 0
    max_score = 0.
    loss_curve = []
    val = True
    start_time = time.time()
    if args.version == "gradient":
        gradient_curve = {}
    for epoch in range(args.num_train_epochs):
        model.train()
        progress_bar.set_description(f"Training epoch[{epoch+1}/{args.num_train_epochs}]")
        for step, batch in enumerate(train_dataloader):
            
            outputs = model(**batch)
            
            loss = outputs.loss + get_aux_loss(model, adapter_name=mode_mapping[args.mode])
            window_start = (step // args.gradient_accumulation_steps) * args.gradient_accumulation_steps
            loss = loss / min(args.gradient_accumulation_steps, len(train_dataloader) - window_start)
            loss_curve.append(loss.item())
            
            accelerator.backward(loss)

            if args.version == "gradient":
                for name, param in model.named_parameters():
                    if param.requires_grad and param.grad is not None:
                        if name not in gradient_curve:
                            gradient_curve[name] = []
                        gradient_curve[name].append(torch.mean(torch.abs(param.grad.detach())).float().cpu().item())

            if (step + 1) % args.gradient_accumulation_steps == 0 or step == len(train_dataloader) - 1:
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                progress_bar.update(1)
                progress_bar.set_postfix(
                    loss=loss.item()
                )
                completed_steps += 1
                val = True
            else:
                val = False

            if val and (completed_steps % args.eval_steps == 0 or completed_steps >= args.max_train_steps):
                if args.version == "statistics":
                    for name, module in model.named_modules():
                        if hasattr(module, "logits") and isinstance(module.logits, list):
                            module.logits = [0 for _ in range(module.num_experts)]
                elif args.version == "gradient":
                    with open(os.path.join(args.statistics_dir, f"{save_file_name}_gradient.json"), "w", encoding="utf-8") as f:
                        json.dump(gradient_curve, f, ensure_ascii=False, indent=2)
                    with open(os.path.join(args.statistics_dir, f"{save_file_name}_loss.json"), "w", encoding="utf-8") as f:
                        json.dump({"loss": loss_curve}, f, ensure_ascii=False, indent=2)
                    exit()
                model.eval()
                eval_results = []
                # for name, module in model.named_modules():
                #     if name.endswith('moe_layer'):
                #         module[mode_mapping[args.mode]].selected_experts_count = [0 for _ in range(module.num_experts)]
                with torch.no_grad():
                    for step, batch in tqdm(enumerate(eval_dataloader), total=len(eval_dataloader), desc="Evaluating"):

                        outputs = model(**batch)
                        # print(outputs.hidden_states[0])
                        predictions = outputs.logits.squeeze(-1) if args.task_name == 'stsb' else outputs.logits.argmax(dim=-1)
                        metric.add_batch(
                            predictions=accelerator.gather(predictions),
                            references=accelerator.gather(batch["labels"]),
                        )
                        # for name, module in model.named_modules():
                        #     if name.endswith('moe_layer'):
                        #         print(module[mode_mapping[args.mode]].selected_experts_count)
                        preds = accelerator.gather(predictions).cpu().numpy().tolist()
                        labels = accelerator.gather(batch["labels"]).cpu().numpy().tolist()
                        if "input_ids" in batch:
                            input_ids = accelerator.gather(batch["input_ids"]).cpu().numpy().tolist()
                        else:
                            input_ids = ["N/A"] * len(preds)

                        for inp, lbl, pred in zip(input_ids, labels, preds):
                            eval_results.append({
                                "input": tokenizer.decode(inp),          # 若想轉回文字，可在此decode
                                "label": lbl,
                                "prediction": pred
                            })

                        if args.version == "statistics":
                            st = {}
                            for name, module in model.named_modules():
                                if hasattr(module, "logits") and isinstance(module.logits, list):
                                    st[name] = module.logits

                            with open(os.path.join(args.statistics_dir, f"{save_file_name}_statistics.json"), "w", encoding="utf-8") as f:
                                json.dump(st, f, ensure_ascii=False, indent=2)
                    if args.version == "statistics":
                        exit()

                    if not args.skip_plot:
                        draw_loss(f"{args.task_name}{args.version}_lr{args.learning_rate}_batch{args.per_device_train_batch_size}", loss_curve, args.output_dir)
                    eval_metric = metric.compute()
                    
                    logger.info(f"epoch {epoch}: {eval_metric}")
                    if eval_metric[metrics[args.task_name]] > max_score:
                        max_score = eval_metric[metrics[args.task_name]]

                        save_path = os.path.join(args.output_dir, f"{save_file_name}.json")
                        with open(save_path, "w", encoding="utf-8") as f:
                            json.dump(eval_results, f, ensure_ascii=False, indent=2)

                        with open(os.path.join(args.output_dir, f"{save_file_name}_expert_count.json"), "w", encoding="utf-8") as f:
                            json.dump(get_experts_count(model, adapter_name=mode_mapping[args.mode]), f, ensure_ascii=False, indent=2)
                model.train()
                if args.time > 0 and (time.time() - start_time) / 3600 >= args.time:
                    exit()
            if completed_steps >= args.max_train_steps:
                break
        if completed_steps >= args.max_train_steps:
            break
    logger.info(f"Max {metrics[args.task_name]}: {max_score}")


    runtime.save_run_config(accelerator, args)

if __name__ == "__main__":
    main()

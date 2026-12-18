#!/usr/bin/env python
# Copyright The HuggingFace Team and The HuggingFace Inc. team. All rights reserved.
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

# /// script
# dependencies = [
#     "transformers @ git+https://github.com/huggingface/transformers.git",
#     "accelerate >= 0.12.0",
#     "datasets >= 1.8.0",
#     "sentencepiece != 0.1.92",
#     "protobuf",
#     "rouge-score",
#     "nltk",
#     "py7zr",
#     "torch >= 1.3",
#     "evaluate",
# ]
# ///

"""
Fine-tuning a 🤗 Transformers model on summarization.
"""
# You can also adapt this script on your own summarization task. Pointers for this are left as comments.

import argparse
import core.fisher_runtime as runtime
import json
import logging
import math
import os
import random
from pathlib import Path
import time

import datasets
import evaluate
import nltk
import numpy as np
import torch
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from datasets import load_dataset
from filelock import FileLock
from huggingface_hub import HfApi
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from torch.nn.utils.rnn import pad_sequence
# from ignite.metrics import Rouge

import transformers
from transformers import (
    CONFIG_MAPPING,
    MODEL_MAPPING,
    AutoConfig,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    SchedulerType,
    get_scheduler,
)
# from models.data_collator import DataCollatorForSeq2Seq
from transformers.utils import check_min_version, is_offline_mode
from transformers.utils.versions import require_version
import core.tools as tools
import logging
from models.modeling_qwen2 import Qwen2ForCausalLM, Qwen2Config
from models.modeling_gemma import GemmaForCausalLM, GemmaConfig
from models.modeling_llama import LlamaForCausalLM, LlamaConfig
from models.modeling_mistral import MistralForCausalLM, MistralConfig
# from models import gd_lora
import peft
from plot.plot import draw_loss
# Will error if the minimal version of Transformers is not installed. Remove at your own risks.
# check_min_version("4.57.0.dev0")
logger = logging.getLogger(__name__)
# logger = get_logger(__name__)
require_version("datasets>=1.8.0", "To fix: pip install -r examples/pytorch/summarization/requirements.txt")

# You should update this to your particular problem to have better documentation of `model_type`
MODEL_CONFIG_CLASSES = list(MODEL_MAPPING.keys())
MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)


# summarization_name_mapping = {
#     "amazon_reviews_multi": ("review_body", "review_title"),
#     "big_patent": ("description", "abstract"),
#     "cnn_dailymail": ("article", "highlights"),
#     "orange_sum": ("text", "summary"),
#     "pn_summary": ("article", "summary"),
#     "psc": ("extract_text", "summary_text"),
#     "samsum": ("dialogue", "summary"),
#     "thaisum": ("body", "summary"),
#     "xglue": ("news_body", "news_title"),
#     "xsum": ("document", "summary"),
#     "wiki_summary": ("article", "highlights"),
# }

task_to_keys = {
    "mbpp": ("query", "answer"),
}

# task_to_info = {
#     "code": ("nickrosh/Evol-Instruct-Code-80k-v1", None, "train"),
# }

task_to_info = {
    "mbpp": ("m-a-p/CodeFeedback-Filtered-Instruction", None, "train"),
}

test_keys = {
    "mbpp": ("text", "test_list", "prompt", "test"),
}

test_info = {
    "mbpp": ("Muennighoff/mbpp", "full", "test", "openai/openai_humaneval", None, "test"),
}

from models import lora_layer, lora_moe_layer, stripv3_layer

mode_mapping = {'lora': 'LORA', 'molora': 'MOLORA', 'stripv3': 'STRIPV3'}
package_mapping = {'lora': lora_layer, 'molora': lora_moe_layer, 'stripv3': stripv3_layer}


max_sim = []
avg_sim = []
def get_aux_loss(model, adapter_name="default") -> torch.Tensor:
        model_loss = torch.tensor(0, dtype=torch.float).to(model.device)
        counter = 0
        msim = []
        asim = []
        for name, module in model.named_modules():
            if name.endswith('moe_layer'):
                # print(name)
                # counter += 1
                layer_loss = module[adapter_name].layer_loss * 1e-2
                model_loss += layer_loss
                msim.append(module[adapter_name].max_similarity)
                asim.append(module[adapter_name].avg_similarity)
        max_sim.append(max(msim))
        avg_sim.append(sum(asim) / len(asim))
        return model_loss

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Finetune a transformers model on a summarization task")
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="The name of the dataset to use (via the datasets library).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--data_num",
        type=int,
        default=320,
    )
    parser.add_argument(
        "--log_dir",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The configuration name of the dataset to use (via the datasets library).",
    )
    parser.add_argument(
        "--eval_steps", type=int, default=2000, help=""
    )
    parser.add_argument(
        "--cache_dir", type=str, default=None, help="A dir to store models/datasets from huggingface."
    )
    parser.add_argument("--time", type=int)
    # parser.add_argument(
    #     "--train_file", type=str, default=None, help="A csv or a json file containing the training data."
    # )
    # parser.add_argument(
    #     "--validation_file", type=str, default=None, help="A csv or a json file containing the validation data."
    # )
    parser.add_argument(
        "--ignore_pad_token_for_loss",
        type=bool,
        default=True,
        help="Whether to ignore the tokens corresponding to padded labels in the loss computation or not.",
    )
    parser.add_argument(
        "--max_source_length",
        type=int,
        default=1024,
        help=(
            "The maximum total input sequence length after "
            "tokenization.Sequences longer than this will be truncated, sequences shorter will be padded."
        ),
    )
    parser.add_argument(
        "--source_prefix",
        type=str,
        default=None,
        help="A prefix to add before every source text (useful for T5 models).",
    )
    parser.add_argument(
        "--preprocessing_num_workers",
        type=int,
        default=None,
        help="The number of processes to use for the preprocessing.",
    )
    parser.add_argument(
        "--overwrite_cache", action="store_true", help="Overwrite the cached training and evaluation sets"
    )
    parser.add_argument(
        "--max_target_length",
        type=int,
        default=128,
        help=(
            "The maximum total sequence length for target text after "
            "tokenization. Sequences longer than this will be truncated, sequences shorter will be padded. "
            "during ``evaluate`` and ``predict``."
        ),
    )
    parser.add_argument(
        "--val_max_target_length",
        type=int,
        default=1400,
        help=(
            "The maximum total sequence length for validation "
            "target text after tokenization.Sequences longer than this will be truncated, sequences shorter will be "
            "padded. Will default to `max_target_length`.This argument is also used to override the ``max_length`` "
            "param of ``model.generate``, which is used during ``evaluate`` and ``predict``."
        ),
    )
    parser.add_argument(
        "--num_beams",
        type=int,
        default=1,
        help=(
            "Number of beams to use for evaluation. This argument will be "
            "passed to ``model.generate``, which is used during ``evaluate`` and ``predict``."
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
        required=False,
    )
    parser.add_argument(
        "--config_name",
        type=str,
        default=None,
        help="Pretrained config name or path if not the same as model_name",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="Pretrained tokenizer name or path if not the same as model_name",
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
    parser.add_argument("--num_experts", type=int, default=8, help="Number of experts.")
    parser.add_argument("--topk", type=int, default=None, help="Top k experts.")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay to use.")
    parser.add_argument("--num_train_epochs", type=int, default=3, help="Total number of training epochs to perform.")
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
    parser.add_argument("--output_dir", type=str, default=None, help="Where to store the final model.")
    # parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--model_type",
        type=str,
        default=None,
        help="Model type to use if training from scratch.",
        choices=MODEL_TYPES,
    )
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument(
        "--hub_model_id", type=str, help="The name of the repository to keep in sync with the local `output_dir`."
    )
    parser.add_argument("--hub_token", type=str, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--trust_remote_code",
        action="store_true",
        help=(
            "Whether to trust the execution of code from datasets/models defined on the Hub."
            " This option should only be set to `True` for repositories you trust and in which you have read the"
            " code, as it will execute code present on the Hub on your local machine."
        ),
    )
    parser.add_argument("--max_length", type=int)
    
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="If the training should continue from a checkpoint folder.",
    )
    parser.add_argument(
        "--with_tracking",
        action="store_true",
        help="Whether to enable experiment trackers for logging.",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="all",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`,'
            ' `"wandb"`, `"comet_ml"` and `"clearml"`. Use `"all"` (default) to report to all integrations. '
            "Only applicable when `--with_tracking` is passed."
        ),
    )
    parser.add_argument("--seed", type=int, default=25252, help="A seed for reproducible training.")
    runtime.add_arguments(parser)
    args = runtime.prepare(parser.parse_args(argv))

    # # Sanity checks
    # if args.dataset_name is None and args.train_file is None and args.validation_file is None:
    #     raise ValueError("Need either a dataset name or a training/validation file.")
    # else:
    #     if args.train_file is not None:
    #         extension = args.train_file.split(".")[-1]
    #         assert extension in ["csv", "json", "jsonl"], "`train_file` should be a csv or a json file."
    #     if args.validation_file is not None:
    #         extension = args.validation_file.split(".")[-1]
    #         assert extension in ["csv", "json", "jsonl"], "`validation_file` should be a csv or a json file."

    # if args.push_to_hub:
    #     assert args.output_dir is not None, "Need an `output_dir` to create a repo when `--push_to_hub` is passed."

    return args


def left_pad_sequences(seqs, padding_value=0):
    """
    seqs: List[List[int]]
    """
    # 轉 tensor
    tensors = [torch.tensor(s) for s in seqs]

    # 找最長長度
    max_len = max(t.size(0) for t in tensors)

    # 建立輸出 tensor（全部先填 padding_value）
    out = torch.full((len(tensors), max_len), padding_value, dtype=tensors[0].dtype)

    # 將每條序列貼到右邊（達成左 pad）
    for i, t in enumerate(tensors):
        out[i, -t.size(0):] = t   # ← 對齊右邊

    return out

def find_last(text, token):
    for i in range(len(text)-1, -1, -1):
        if text[i:i+len(token)] == token:
            return i+1
    return -1

def main(argv=None):
    args = parse_args(argv)
    if args.mode == "stripv3":
        from methods.stripv3.stripv3_runtime import main as strip_main
        return strip_main(args)
    if args.action != "train" or args.train_file or args.validation_file:
        raise ValueError("run_code retains FisherMoE code datasets; use run_generation for local-data training/prediction")

    train_dataset_name, train_subset, train_split = task_to_info[args.dataset_name]
    input_column, label_column = task_to_keys[args.dataset_name]
    test_input1, test_cases1, test_input2, test_cases2 = test_keys[args.dataset_name]
    test_dataset_name1, test_subset1, test_split1, test_dataset_name2, test_subset2, test_split2 = test_info[args.dataset_name]
    logger = tools.get_logger(f"{args.dataset_name}_{args.model_name_or_path.split('/')[-1]}_{args.mode}_r{args.lora_rank}_alpha{args.lora_alpha}_data{args.data_num}_{args.version}", args.log_dir)
    # Initialize the accelerator. We will let the accelerator handle device placement for us in this example.
    # If we're using tracking, we also need to initialize it here and it will by default pick up all supported trackers
    # in the environment
    accelerator_log_kwargs = {}

    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps, **accelerator_log_kwargs)

    set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.push_to_hub:
            # Retrieve of infer repo_name
            repo_name = args.hub_model_id
            if repo_name is None:
                repo_name = Path(args.output_dir).absolute().name
            # Create repo and retrieve repo_id
            api = HfApi()
            repo_id = api.create_repo(repo_name, exist_ok=True, token=args.hub_token).repo_id

            with open(os.path.join(args.output_dir, ".gitignore"), "w+") as gitignore:
                if "step_*" not in gitignore:
                    gitignore.write("step_*\n")
                if "epoch_*" not in gitignore:
                    gitignore.write("epoch_*\n")
        elif args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    train_dataset = load_dataset(
        train_dataset_name, train_subset, trust_remote_code=True, cache_dir=args.cache_dir
    )
    
    test_dataset2 = load_dataset(
        test_dataset_name2, test_subset2, trust_remote_code=True, cache_dir=args.cache_dir
    )
    
    if args.config_name:
        config = AutoConfig.from_pretrained(args.config_name, trust_remote_code=args.trust_remote_code, cache_dir=args.cache_dir)
    elif args.model_name_or_path:
        config = AutoConfig.from_pretrained(args.model_name_or_path, trust_remote_code=args.trust_remote_code, cache_dir=args.cache_dir)
    else:
        config = CONFIG_MAPPING[args.model_type]()
        logger.warning("You are instantiating a new config instance from scratch.")

    if args.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(
            args.tokenizer_name, use_fast=not args.use_slow_tokenizer, trust_remote_code=args.trust_remote_code, padding_side="left", cache_dir=args.cache_dir
        )
    elif args.model_name_or_path:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path, use_fast=not args.use_slow_tokenizer, trust_remote_code=args.trust_remote_code, padding_side="left", cache_dir=args.cache_dir
        )
    else:
        raise ValueError(
            "You are instantiating a new tokenizer from scratch. This is not supported by this script. "
            "You can do it from another script, save it, and load it from here, using --tokenizer_name."
        )

    if args.model_name_or_path:
        factories = {'llama': LlamaForCausalLM, 'qwen2': Qwen2ForCausalLM,
                     'mistral': MistralForCausalLM, 'gemma': GemmaForCausalLM}
        model = factories[config.model_type].from_pretrained(args.model_name_or_path, config=config)
        if False:  # No baseline rank multiplication; rank is per expert.
            lora_rank = args.lora_rank*args.num_experts
            lora_alpha = args.lora_alpha*args.num_experts
        else:
            lora_rank = args.lora_rank
            lora_alpha = args.lora_alpha
        model = runtime.install(model, args)
        # tokenizer.add_special_tokens({'sep_token': '<SEP>'})
        # model.resize_token_embeddings(len(tokenizer))
        num_param = 0
        sep_id = tokenizer.sep_token_id
        # print(sep_id)
        # exit()
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        model.config.pad_token_id = tokenizer.eos_token_id
        model.pad_token_id = tokenizer.eos_token_id

        for name, param in model.named_parameters():
            if param.requires_grad:
                sub_num_param = 1
                for dim in param.shape:
                    sub_num_param *= dim  
                num_param += sub_num_param

        logger.info("Number of Trainable Parameters: %d" % (int(num_param)))
        model = model.to(dtype=getattr(torch, args.torch_dtype))
    else:
        logger.info("Training new model from scratch")
        model = LlamaConfig.from_config(config, trust_remote_code=args.trust_remote_code, cache_dir=args.cache_dir)
    
    # We resize the embeddings only when necessary to avoid index errors. If you are creating a model from scratch
    # on a small vocab and want a smaller embedding size, remove this test.
    embedding_size = model.get_input_embeddings().weight.shape[0]
    if len(tokenizer) > embedding_size:
        model.resize_token_embeddings(len(tokenizer))
    model.config.decoder_start_token_id = tokenizer.bos_token_id
    # if model.config.decoder_start_token_id is None:
    #     raise ValueError("Make sure that `config.decoder_start_token_id` is correctly defined")
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id
    prefix = args.source_prefix if args.source_prefix is not None else ""

    # Preprocessing the datasets.
    # First we tokenize all the texts.
    train_column_names = train_dataset[train_split].column_names
    # test_column_names = test_dataset[test_split].column_names

    if args.val_max_target_length is None:
        args.val_max_target_length = args.max_target_length

    # Temporarily set max_target_length for training.
    max_target_length = args.max_target_length
    padding = "max_length" if args.pad_to_max_length else False
    instruction = "Write a correct and efficient Python function that solves the given programming problem according to the specification."
    def preprocess_function(examples):

        inputs = [examples[input_column][i] for i in range(len(examples[input_column])) if examples["lang"][i].lower() == "python"]
        # print(examples[label_column])
        targets = [examples[label_column][i] for i in range(len(examples[label_column])) if examples["lang"][i].lower() == "python"] # [each.split('```')[1] for each in examples[label_column]]
        for i in range(len(targets)):
            if "```" in targets[i]:
                targets[i] = targets[i].split('```')[1][7:]
            # print(targets[i])
        inputs = [f"{prefix}{instruction}\n\n### Programming problem:\n{inputs[i]}\n\n### Code:\n{targets[i]} {tokenizer.eos_token}" for i in range(len(inputs))]
        # inputs = [each for each in inputs if len(each) < 1500]
        model_inputs = tokenizer(inputs, padding=False)#, max_length=args.max_length, padding=True, truncation=True)
        selected_ids = [i for i in range(len(model_inputs["input_ids"])) if len(model_inputs["input_ids"][i]) < args.max_length]
        model_inputs = {key: [model_inputs[key][i] for i in selected_ids] for key in model_inputs}
        # print(max([len(each) for each in model_inputs["input_ids"]]))
        model_inputs["labels"] = model_inputs["input_ids"]
        return model_inputs
    
    class mbpp(torch.utils.data.Dataset):
        def __init__(self, args):
            self.dataset = load_dataset(
                test_dataset_name1, test_subset1, split=test_split1, trust_remote_code=True, cache_dir=args.cache_dir
            ).to_dict()
            self.dataset = [{key: self.dataset[key][i] for key in self.dataset} for i in range(len(self.dataset[test_input1]))]
        
        def __len__(self):
            return len(self.dataset)
        
        def __getitem__(self, idx):
            example = self.dataset[idx]
            input_text = f"{prefix}{instruction}\n\n### Programming problem:\n{example['text']}\n\n### Code:\n"
            return {"id": example["task_id"], "problem": example["text"], "input_text": input_text, "ground_truth": example["code"], "test_cases": example["test_list"]}

    class humaneval(torch.utils.data.Dataset):
        def __init__(self, args):
            self.dataset = load_dataset(
                test_dataset_name2, test_subset2, split=test_split2, trust_remote_code=True, cache_dir=args.cache_dir
            ).to_dict()
            self.dataset = [{key: self.dataset[key][i] for key in self.dataset} for i in range(len(self.dataset[test_input2]))]
        
        def __len__(self):
            return len(self.dataset)
        
        def __getitem__(self, idx):
            example = self.dataset[idx]
            input_text = f"{prefix}{instruction}\n\n### Programming problem:\n{example['prompt']}\n\n### Code:\n"
            return {"id": example["task_id"], "problem": example["prompt"], "input_text": input_text, "ground_truth": example["canonical_solution"], "test_cases": example["test"]}
    # def preprocess_function_eval(examples):
    #     inputs = examples[test_input1]
    #     # print(inputs[0])
    #     inputs = [f"{prefix}{instruction}\n\n### Instruction:\n{inputs[i][0]} {inputs[i][1]}\n\n### Response:\n" for i in range(len(inputs))]
    #     # print(inputs[0])
    #     # exit()
    #     model_inputs = tokenizer(inputs, max_length=args.max_length, padding=True, truncation=True)
        
    #     return model_inputs

    with accelerator.main_process_first():
        train_dataset = train_dataset[train_split].map(
            preprocess_function,
            batched=True,
            num_proc=args.preprocessing_num_workers,
            remove_columns=train_column_names,
            load_from_cache_file=not args.overwrite_cache,
            desc="Running tokenizer on dataset",
        )

        # Temporarily set max_target_length for validation.
        # max_target_length = args.val_max_target_length
        # eval_dataset = test_dataset[test_split].map(
        #     preprocess_function_eval,
        #     batched=True,
        #     num_proc=args.preprocessing_num_workers,
        #     remove_columns=test_column_names,
        #     load_from_cache_file=not args.overwrite_cache,
        #     desc="Running tokenizer on dataset",
        # )
    # {"id": example["task_id"], "problem": example["prompt"], "input_text": input_text, "ground_truth": example["canonical_solution"], "test_cases": example["test"]}
    def collate_fn(batch):
        inputs = [example["input_text"] for example in batch]
        model_inputs = tokenizer(inputs, max_length=args.max_length, padding=True, truncation=True, return_tensors="pt").to("cuda")
        # attention_mask = [torch.tensor(example["attention_mask"]) for example in batch]
        # input_ids = left_pad_sequences(input_ids, padding_value=tokenizer.pad_token_id)
        # attention_mask = left_pad_sequences(attention_mask, padding_value=0)
        return model_inputs, [example["id"] for example in batch], [example["problem"] for example in batch], [example["ground_truth"] for example in batch], [example["test_cases"] for example in batch]
    label_pad_token_id = -100 if args.ignore_pad_token_for_loss else tokenizer.pad_token_id
    if accelerator.mixed_precision == "fp8":
        pad_to_multiple_of = 16
    elif accelerator.mixed_precision != "no":
        pad_to_multiple_of = 8
    else:
        pad_to_multiple_of = None
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=label_pad_token_id,
        pad_to_multiple_of=pad_to_multiple_of,
    )
    # for each in train_dataset:
    #     for key in each:
    #         print(f"{key}: {each[key]}")
    #     exit()
    train_dataloader = DataLoader(
        train_dataset, shuffle=True, collate_fn=data_collator, batch_size=args.per_device_train_batch_size
    )
    eval_dataloader1 = DataLoader(dataset=mbpp(args), collate_fn=collate_fn, batch_size=args.per_device_eval_batch_size)
    eval_dataloader2 = DataLoader(dataset=humaneval(args), collate_fn=collate_fn, batch_size=args.per_device_eval_batch_size)

    # Optimizer
    # Split weights in two groups, one with weight decay and the other not.
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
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
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps
        if overrode_max_train_steps
        else args.max_train_steps * accelerator.num_processes,
    )
    logging.getLogger("evaluate").setLevel(logging.CRITICAL)
    # Prepare everything with our `accelerator`.
    model, optimizer, train_dataloader, eval_dataloader1, eval_dataloader2, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader1, eval_dataloader2, lr_scheduler
    )

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # Train!
    total_batch_size = args.per_device_train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.per_device_train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    completed_steps = 0
    starting_epoch = 0
    
    progress_bar.update(completed_steps)
    loss_list = []
    output_list = []
    for epoch in range(starting_epoch, args.num_train_epochs):
        model.train()
        progress_bar.set_description(f"Epoch [{epoch}/{args.num_train_epochs}]")
        if args.with_tracking:
            total_loss = 0
        
        active_dataloader = train_dataloader
        for step, batch in enumerate(active_dataloader):
            with accelerator.accumulate(model):

                outputs = model(**batch)
                loss = outputs.loss + get_aux_loss(model, adapter_name=mode_mapping[args.mode])
                progress_bar.set_postfix(loss=loss.item())
                loss_list.append(loss.item())
                # We keep track of the loss at each epoch
                if args.with_tracking:
                    total_loss += loss.detach().float()
                accelerator.backward(loss)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                completed_steps += 1

            if accelerator.sync_gradients and (completed_steps % args.eval_steps == 0 or completed_steps >= args.max_train_steps):
                
                

                model.eval()
                
                if not args.skip_plot: draw_loss(f"{args.dataset_name}_{args.model_name_or_path.split('/')[-1]}_{args.mode}_{args.version}", loss_list, args.output_dir)
                if "Qwen" in args.model_name_or_path:
                    gen_kwargs = {
                        "max_new_tokens": args.max_length,
                        "num_beams": args.num_beams,
                        "pad_token_id": tokenizer.eos_token_id,
                    }
                else:
                    gen_kwargs = {
                        "max_length": args.max_length,
                        "num_beams": args.num_beams,
                        "pad_token_id": tokenizer.eos_token_id,
                    }
                eval_results = []
                for step, (batch, ids, problems, ground_truths, test_cases) in tqdm(enumerate(eval_dataloader1), total=len(eval_dataloader1), desc="Evaluating"):
                    with torch.no_grad():
                        # print("\n Before generation \n")
                        generated_tokens = accelerator.unwrap_model(model).generate(
                            batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                            **gen_kwargs,
                        )
                        # print("After generation")
                        generated_tokens = accelerator.pad_across_processes(
                            generated_tokens, dim=1, pad_index=tokenizer.pad_token_id
                        )

                        
                        generated_tokens = accelerator.gather_for_metrics(generated_tokens)
                        generated_tokens = generated_tokens.cpu().numpy()

                        if isinstance(generated_tokens, tuple):
                            generated_tokens = generated_tokens[0]
                        decoded_preds = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

                        # decoded_preds, decoded_labels, decoded_references = postprocess_text(decoded_preds, decoded_labels)
                        inputs = tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=True)
                        for i in range(len(decoded_preds)):
                            eval_results.append(
                                {
                                    "id": ids[i],
                                    "problem": problems[i],
                                    "answer": decoded_preds[i],
                                    "ground_truth": ground_truths[i],
                                    "test_cases": test_cases[i],
                                }
                            )

                with open(os.path.join(args.output_dir, f"mbpp_{args.model_name_or_path.split('/')[-1]}_{args.mode}_r{args.lora_rank}_alpha{args.lora_alpha}_seed{args.seed}_data{args.data_num}_{args.version}_step{completed_steps}.json"), "w") as f:
                    json.dump(eval_results, f, ensure_ascii=False, indent=2)
                
                # eval_results = []
                # for step, (batch, ids, problems, ground_truths, test_cases) in tqdm(enumerate(eval_dataloader2), total=len(eval_dataloader2), desc="Evaluating"):
                #     with torch.no_grad():
                #         # print("\n Before generation \n")
                #         generated_tokens = accelerator.unwrap_model(model).generate(
                #             batch["input_ids"],
                #             attention_mask=batch["attention_mask"],
                #             **gen_kwargs,
                #         )
                #         # print("After generation")
                #         generated_tokens = accelerator.pad_across_processes(
                #             generated_tokens, dim=1, pad_index=tokenizer.pad_token_id
                #         )

                        
                #         generated_tokens = accelerator.gather_for_metrics(generated_tokens)
                #         generated_tokens = generated_tokens.cpu().numpy()

                #         if isinstance(generated_tokens, tuple):
                #             generated_tokens = generated_tokens[0]
                #         decoded_preds = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

                #         # decoded_preds, decoded_labels, decoded_references = postprocess_text(decoded_preds, decoded_labels)
                #         inputs = tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=True)
                #         for i in range(len(decoded_preds)):
                #             eval_results.append(
                #                 {
                #                     "id": ids[i],
                #                     "problem": problems[i],
                #                     "answer": decoded_preds[i],
                #                     "ground_truth": ground_truths[i],
                #                     "test_cases": test_cases[i],
                #                 }
                #             )

                # with open(os.path.join(args.output_dir, f"humaneval_{args.model_name_or_path.split('/')[-1]}_{args.mode}_r{args.lora_rank}_alpha{args.lora_alpha}_data{args.data_num}_{args.version}_step{completed_steps}.json"), "w") as f:
                #     json.dump(eval_results, f, ensure_ascii=False, indent=2)
                model.train()


            if completed_steps >= args.max_train_steps:
                break
        if completed_steps >= args.max_train_steps:
            break
    runtime.save_run_config(accelerator, args)

if __name__ == "__main__":
    main()

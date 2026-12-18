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
from core.tools import get_logger
from accelerate.utils import set_seed
from datasets import load_dataset
from filelock import FileLock
from huggingface_hub import HfApi
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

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
    "gsm8k": ("question", "answer"),
    "cnn_dailymail": ("article", "highlights"),
}

task_to_info = {
    "gsm8k": ("openai/gsm8k", "main", "train", "test"),
    "cnn_dailymail": ("abisee/cnn_dailymail", "1.0.0", "train", "test")
}

from models import lora_layer, lora_moe_layer, stripv3_layer

mode_mapping = {'lora': 'LORA', 'molora': 'MOLORA', 'stripv3': 'STRIPV3'}
package_mapping = {'lora': lora_layer, 'molora': lora_moe_layer, 'stripv3': stripv3_layer}

max_sim = []
avg_sim = []
def get_aux_loss(model, adapter_name="default") -> torch.Tensor:
        model_loss = torch.tensor(0, dtype=torch.float).to(model.device)
        counter = 0
        max_losses = []
        avg_losses = []
        
        for name, module in model.named_modules():
            if hasattr(module, "layer_loss") and module.layer_loss != 0.0:
                # print(name)
                # counter += 1
                layer_loss = module.layer_loss * 1e-2
                max_losses.append(module.max_similarity)
                avg_losses.append(module.avg_similarity)
                model_loss += layer_loss
        
        if len(max_losses) > 0:                
            print("max aux loss:", sum(max_losses)/len(max_losses))
            print("avg aux loss:", sum(avg_losses)/len(avg_losses))
            max_sim.append(sum(max_losses) / len(max_losses))
            avg_sim.append(sum(avg_losses) / len(avg_losses))
        return model_loss

# def get_aux_loss(model, adapter_name="default") -> torch.Tensor:
#         model_loss = torch.tensor(0, dtype=torch.float).to(model.device)
#         counter = 0
#         for name, module in model.named_modules():
#             if name.endswith('moe_layer'):
#                 # print(name)
#                 # counter += 1
#                 layer_loss = module[adapter_name].layer_loss * 1e-2
#                 model_loss += layer_loss
#         return model_loss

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
        default=400,
        help=(
            "The maximum total sequence length for target text after "
            "tokenization. Sequences longer than this will be truncated, sequences shorter will be padded. "
            "during ``evaluate`` and ``predict``."
        ),
    )
    parser.add_argument(
        "--val_max_target_length",
        type=int,
        default=500,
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
    # parser.add_argument(
    #     "--text_column",
    #     type=str,
    #     default=None,
    #     help="The name of the column in the datasets containing the full texts (for summarization).",
    # )
    # parser.add_argument(
    #     "--summary_column",
    #     type=str,
    #     default=None,
    #     help="The name of the column in the datasets containing the summaries (for summarization).",
    # )
    parser.add_argument(
        "--scores_dir", type=str, default=None, help="A dir to store score files."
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
    parser.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay to use.")
    parser.add_argument("--num_train_epochs", type=int, default=3, help="Total number of training epochs to perform.")
    # parser.add_argument("--num_experts", type=int, default=8, help="Number of experts.")
    # parser.add_argument("--topk", type=int, default=None, help="Top k experts.")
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
    parser.add_argument("--num_experts", type=int, default=8, help="Number of experts.")
    parser.add_argument("--topk", type=int, default=None, help="Top k experts.")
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
    # parser.add_argument(
    #     "--checkpointing_steps",
    #     type=str,
    #     default=None,
    #     help="Whether the various states should be saved at the end of every n steps, or 'epoch' for each epoch.",
    # )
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
    parser.add_argument("--seed", type=int, help="A seed for reproducible training.")
    runtime.add_arguments(parser)
    import methods.stripv4.stripv4_runtime as stripv4_runtime
    import methods.stripv5.stripv5_runtime as stripv5_runtime
    import methods.stripv6.stripv6_runtime as stripv6_runtime
    import methods.stripv8.stripv8_runtime as stripv8_runtime
    import methods.stripv9.stripv9_runtime as stripv9_runtime
    import methods.stripv10.stripv10_runtime as stripv10_runtime
    stripv4_runtime.add_arguments(parser)
    stripv5_runtime.add_arguments(parser)
    stripv6_runtime.add_arguments(parser)
    stripv8_runtime.add_arguments(parser)
    stripv9_runtime.add_arguments(parser)
    stripv10_runtime.add_arguments(parser)
    args = parser.parse_args(argv)
    if args.mode.lower() == "stripv7":
        parser.error("STRIPv7 is currently available through run_reasoning.py")
    args = runtime.prepare(args, allow_stripv4=True)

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


def main(argv=None):
    args = parse_args(argv)
    if args.mode == "stripv11":
        raise ValueError("This MLP-only STRIPv11 implementation uses run_reasoning.py; NLG support is not implemented")
    if args.mode == "stripv10":
        from methods.stripv10.stripv10_generation import run
        return run(args)
    if args.mode == "stripv9":
        from methods.stripv9.stripv9_generation import run
        return run(args)
    if args.mode == "stripv8":
        from methods.stripv8.stripv8_generation import run
        return run(args)
    if args.mode == "stripv4":
        from methods.stripv4.stripv4_generation import run
        return run(args)
    if args.mode == "stripv6_layer":
        from core.strip_generation_common import run
        import methods.stripv6.stripv6_layer_runtime as stripv6_layer_runtime
        return run(args, pruning_runtime=stripv6_layer_runtime, verify_pruning=True)
    if args.mode == "stripv6_prompt":
        from core.strip_generation_common import run
        import methods.stripv6.stripv6_prompt_runtime as stripv6_prompt_runtime
        return run(args, pruning_runtime=stripv6_prompt_runtime, verify_pruning=True)
    if args.mode in ("stripv5", "stripv6"):
        from core.strip_generation_common import run
        if args.mode == "stripv5":
            import methods.stripv5.stripv5_runtime as stripv5_runtime
            return run(args, pruning_runtime=stripv5_runtime, verify_pruning=True, labeled_calibration=True)
        import methods.stripv6.stripv6_runtime as stripv6_runtime
        return run(args, pruning_runtime=stripv6_runtime, verify_pruning=True)
    if args.mode == "stripv3":
        from methods.stripv3.stripv3_runtime import main as strip_main
        return strip_main(args)

    dataset_name, subset, train_split, test_split = task_to_info[args.dataset_name]
    input_column, output_column = task_to_keys[args.dataset_name]


    save_file_name = f"{args.dataset_name}_{args.model_name_or_path.split('/')[-1]}_{args.mode}_r{args.lora_rank}_alpha{args.lora_alpha}_experts{args.num_experts}_topk{args.topk}_seed{args.seed}_data{args.data_num}_{args.version}"
    logger = get_logger(save_file_name, args.log_dir)
    accelerator_log_kwargs = {}

    accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps, **accelerator_log_kwargs)

    # if accelerator.is_local_main_process:
    #     datasets.utils.logging.set_verbosity_warning()
    #     transformers.utils.logging.set_verbosity_info()
    # else:
    #     datasets.utils.logging.set_verbosity_error()
    #     transformers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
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

    # Get the datasets: you can either provide your own CSV/JSON/TXT training and evaluation files (see below)
    # or just provide the name of one of the public datasets available on the hub at https://huggingface.co/datasets/
    # (the dataset will be downloaded automatically from the datasets Hub).
    #
    # For CSV/JSON files, this script will use the column called 'text' or the first column if no column called
    # 'text' is found. You can easily tweak this behavior (see below).
    #
    # In distributed training, the load_dataset function guarantee that only one local process can concurrently
    # download the dataset.
    raw_datasets = (runtime.local_data(args, train_split, test_split) if args.train_file else
                    load_dataset(dataset_name, subset, trust_remote_code=args.trust_remote_code))
    
    if args.config_name:
        config = AutoConfig.from_pretrained(args.config_name, trust_remote_code=args.trust_remote_code)
    elif args.model_name_or_path:
        config = AutoConfig.from_pretrained(args.model_name_or_path, trust_remote_code=args.trust_remote_code)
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

        num_param = 0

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
    column_names = raw_datasets["train"].column_names

    if args.val_max_target_length is None:
        args.val_max_target_length = args.max_target_length

    # Temporarily set max_target_length for training.
    max_target_length = args.max_target_length
    padding = "max_length" if args.pad_to_max_length else False
    instruction = "Solve the grade-school math word problem step by step and provide the final numeric answer.\n\n"
    def preprocess_function(examples):
        inputs = examples[input_column]
        targets = examples[output_column]
        inputs = [prefix + instruction + inputs[i] + "\nSolution:\n" + targets[i] + tokenizer.eos_token for i in range(len(inputs))]
        model_inputs = tokenizer(inputs, padding=padding, truncation=True)
        
        # Tokenize targets with the `text_target` keyword argument
        labels = tokenizer(text_target=inputs, padding=padding, truncation=True)
        # ids = tokenizer(text_target=targets, padding=padding, truncation=True)["input_ids"]
        # print(max(len(each) for each in ids))
        # If we are padding here, replace all tokenizer.pad_token_id in the labels by -100 when we want to ignore
        # padding in the loss.
        if padding == "max_length" and args.ignore_pad_token_for_loss:
            labels["input_ids"] = [
                [(l if l != tokenizer.pad_token_id else -100) for l in label] for label in labels["input_ids"]
            ]

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    
    def preprocess_function_eval(examples):
        inputs = examples[input_column]
        targets = examples[output_column]
        inputs = [prefix + instruction + inputs[i] + "\nSolution:\n" for i in range(len(inputs))]
        targets = [inputs[i] + targets[i] for i in range(len(targets))]
        model_inputs = tokenizer(inputs, padding=padding, truncation=True)
        # print(max(len(each) for each in model_inputs["input_ids"]))
        # Tokenize targets with the `text_target` keyword argument
        labels = tokenizer(text_target=targets, padding=padding, truncation=True)

        # If we are padding here, replace all tokenizer.pad_token_id in the labels by -100 when we want to ignore
        # padding in the loss.
        if padding == "max_length" and args.ignore_pad_token_for_loss:
            labels["input_ids"] = [
                [(l if l != tokenizer.pad_token_id else -100) for l in label] for label in labels["input_ids"]
            ]

        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    with accelerator.main_process_first():
        train_dataset = raw_datasets[train_split].map(
            preprocess_function,
            batched=True,
            num_proc=args.preprocessing_num_workers,
            remove_columns=column_names,
            load_from_cache_file=not args.overwrite_cache,
            desc="Running tokenizer on dataset",
        )

        # Temporarily set max_target_length for validation.
        max_target_length = args.val_max_target_length
        eval_dataset = raw_datasets[test_split].map(
            preprocess_function_eval,
            batched=True,
            num_proc=args.preprocessing_num_workers,
            remove_columns=column_names,
            load_from_cache_file=not args.overwrite_cache,
            desc="Running tokenizer on dataset",
        )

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

    def postprocess_text(preds, labels):
        preds = [pred.strip() for pred in preds]
        labels = [label.strip() for label in labels]

        # rougeLSum expects newline after each sentence
        preds = [pred.strip() for pred in preds]
        labels = [label.strip() for label in labels]

        return preds, labels

    train_dataloader = DataLoader(
        train_dataset, shuffle=True, collate_fn=data_collator, batch_size=args.per_device_train_batch_size
    )
    eval_dataloader = DataLoader(eval_dataset, collate_fn=data_collator, batch_size=args.per_device_eval_batch_size)

    if args.action == 'predict':
        runtime.predict_generation(model, tokenizer, eval_dataloader, accelerator, args)
        return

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

    # Prepare everything with our `accelerator`.
    model, optimizer, train_dataloader, eval_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, lr_scheduler
    )
    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # # Figure out how many steps we should save the Accelerator states
    # checkpointing_steps = args.checkpointing_steps
    # if checkpointing_steps is not None and checkpointing_steps.isdigit():
    #     checkpointing_steps = int(checkpointing_steps)

    # Metric
    # metric = evaluate.load("rouge")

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
    
    # update the progress_bar if load from checkpoint
    progress_bar.update(completed_steps)
    loss_list = []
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
                with open(os.path.join(args.output_dir, "similarity.json"), "w") as f:
                    json.dump({"max_sim": max_sim, "avg_sim": avg_sim}, f, ensure_ascii=False, indent=2)
                model.eval()
                eval_results = []
                if not args.skip_plot: draw_loss(f"{args.dataset_name}_{args.model_name_or_path.split('/')[-1]}_{args.mode}_{args.version}", loss_list, args.output_dir)
                gen_kwargs = {
                    "max_new_tokens": args.max_new_tokens,
                    "use_cache": True,
                    "num_beams": args.num_beams,
                    "pad_token_id": tokenizer.eos_token_id,
                }
                for step, batch in tqdm(enumerate(eval_dataloader), total=len(eval_dataloader), desc="Evaluating"):
                    
                    with torch.no_grad():
                        generated_tokens = accelerator.unwrap_model(model).generate(
                            batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                            **gen_kwargs,
                        )
                        generated_tokens = accelerator.pad_across_processes(
                            generated_tokens, dim=1, pad_index=tokenizer.pad_token_id
                        )
                        labels = batch["labels"]
                        if not args.pad_to_max_length:
                            # If we did not pad to max length, we need to pad the labels too
                            labels = accelerator.pad_across_processes(batch["labels"], dim=1, pad_index=tokenizer.pad_token_id)

                        generated_tokens, labels = accelerator.gather_for_metrics((generated_tokens, labels))
                        generated_tokens = generated_tokens[:, batch["input_ids"].shape[1]:].cpu().numpy()
                        labels = labels.cpu().numpy()

                        if args.ignore_pad_token_for_loss:
                            # Replace -100 in the labels as we can't decode them.
                            labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
                        if isinstance(generated_tokens, tuple):
                            generated_tokens = generated_tokens[0]
                        decoded_preds = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
                        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
                        # Some simple post-processing
                        decoded_preds, decoded_labels = postprocess_text(decoded_preds, decoded_labels)
                        # for each in decoded_preds[:1]:
                            # print(each)
                        # exit()
                        if True:
                            # GSM8K requires special handling to extract the final answer from the generated text
                            # inputs = tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=True)
                            for i in range(len(decoded_preds)):
                                eval_results.append(
                                    {
                                        # "input": inputs[i],
                                        "prediction": decoded_preds[i],
                                        "label": decoded_labels[i],
                                    }
                                )
                            # break
                        else:
                            pass
                            # metric.add_batch(
                            #     predictions=decoded_preds,
                            #     references=decoded_labels,
                            # )
                if accelerator.is_main_process:
                    with open(os.path.join(args.output_dir, f"{args.dataset_name}_{args.model_name_or_path.split('/')[-1]}_{args.mode}_r{args.lora_rank}_alpha{args.lora_alpha}_experts{args.num_experts}_topk{args.topk}_seed{args.seed}_{args.version}_step{completed_steps}.json"), "w") as f:
                        json.dump(eval_results, f, ensure_ascii=False, indent=2)
                else:
                    pass
                    # result = metric.compute(use_stemmer=True)
                    # result = {k: round(v * 100, 4) for k, v in result.items()}

                    # logger.info(result)

                   


            model.train()
            if completed_steps >= args.max_train_steps:
                break
        if completed_steps >= args.max_train_steps:
            break
    runtime.save_run_config(accelerator, args)

if __name__ == "__main__":
    main()

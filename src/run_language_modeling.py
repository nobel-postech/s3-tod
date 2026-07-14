#!/usr/bin/env python3
# coding=utf-8
# Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team.
# Copyright (c) 2018, NVIDIA CORPORATION.  All rights reserved.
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

import argparse
import glob
import json
import logging
import os
import re
import shutil
from ast import literal_eval
from typing import Dict, List, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm, trange

from transformers import (
    MODEL_WITH_LM_HEAD_MAPPING,
    WEIGHTS_NAME,
    AdamW,
    AutoConfig,
    AutoModelWithLMHead,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    get_linear_schedule_with_warmup,
)

from common import (
    AUX_QUESTION_SET,
    QUESTION_SET,
    SLOT_VALUE_DESC,
    TASK,
    get_slot_order,
    reduce_and_sum,
    resolve_context_for_lm,
    set_seed,
    tokenize_and_pad,
)

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    from tensorboardX import SummaryWriter


logger = logging.getLogger(__name__)

MODEL_CONFIG_CLASSES = list(MODEL_WITH_LM_HEAD_MAPPING.keys())
MODEL_TYPES = tuple(conf.model_type for conf in MODEL_CONFIG_CLASSES)

SLOT_ORDER_DEFAULT = [
    "event",
    "thought",
    "symptoms",
    "cognitive distortion",
    "client cognitive distortion",
    "system response",
]
SLOT_ORDER_RANDOM_SHUFFLED = [
    "system response",
    "cognitive distortion",
    "thought",
    "event",
    "symptoms",
    "client cognitive distortion",
]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class TextDataset(Dataset):
    def __init__(
        self, tokenizer: PreTrainedTokenizer, args, file_path: str, block_size: int = 512
    ):
        assert os.path.isfile(file_path)
        logger.info(f"Creating features from dataset file at {file_path}")

        self.examples = pd.read_csv(file_path, converters={"belief_state": literal_eval})
        self.examples.dropna(subset=["response"], inplace=True)

        self.tokenizer = tokenizer
        self.block_size = block_size

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        sample = self.examples.iloc[i]
        context, question_for_response = resolve_context_for_lm(sample)
        response = sample["response"].strip()
        bs = sample["belief_state"]

        return dict(
            event_input=f"task: {TASK['dst']} || context: {context} || question: {QUESTION_SET['event']}",
            event_target=str(bs["event"]) if "event" in bs else "Not mentioned",
            thought_input=f"task: {TASK['dst']} || context: {context} || question: {QUESTION_SET['thought']}",
            thought_target=str(bs["thought"]) if "thought" in bs else "Not mentioned",
            symp_input=f"task: {TASK['dst']} || context: {context} || question: {QUESTION_SET['symptoms']}",
            symp_target="||".join(bs["symptoms"]) if "symptoms" in bs else "Not mentioned",
            dist_input=f"task: {TASK['dst']} || context: {context} || question: {QUESTION_SET['cognitive distortion']}",
            dist_target=str(bs["cognitive distortion"]) if "cognitive distortion" in bs else "Not mentioned",
            udist_input=f"task: {TASK['dst']} || context: {context} || question: {QUESTION_SET['client cognitive distortion']}",
            udist_target=str(bs["client cognitive distortion"]) if "client cognitive distortion" in bs else "Not mentioned",
            dia_input=f"task: {TASK['response']} || context: {context} || question: {question_for_response}",
            dia_target=str(response),
            aux_event_input=f"task: {TASK['dst-aux']} || context: {context} || question: {AUX_QUESTION_SET['event']}",
            aux_event_target="Yes" if "event" in bs else "Not mentioned",
            aux_thought_input=f"task: {TASK['dst-aux']} || context: {context} || question: {AUX_QUESTION_SET['thought']}",
            aux_thought_target="Yes" if "thought" in bs else "Not mentioned",
            aux_symp_input=f"task: {TASK['dst-aux']} || context: {context} || question: {AUX_QUESTION_SET['symptoms']}",
            aux_symp_target="Yes" if "symptoms" in bs else "Not mentioned",
            aux_dist_input=f"task: {TASK['dst-aux']} || context: {context} || question: {AUX_QUESTION_SET['cognitive distortion']}",
            aux_dist_target="Yes" if "cognitive distortion" in bs else "Not mentioned",
            aux_udist_input=f"task: {TASK['dst-aux']} || context: {context} || question: {AUX_QUESTION_SET['client cognitive distortion']}",
            aux_udist_target="Yes" if "client cognitive distortion" in bs else "Not mentioned",
        )


def collate_fn(examples: List[Dict]) -> Dict[str, List]:
    keys = [
        "event_input", "event_target",
        "thought_input", "thought_target",
        "symp_input", "symp_target",
        "dist_input", "dist_target",
        "udist_input", "udist_target",
        "dia_input", "dia_target",
        "aux_event_input", "aux_event_target",
        "aux_thought_input", "aux_thought_target",
        "aux_symp_input", "aux_symp_target",
        "aux_dist_input", "aux_dist_target",
        "aux_udist_input", "aux_udist_target",
    ]
    return {key: [ex[key] for ex in examples] for key in keys}


def load_and_cache_examples(args, tokenizer, evaluate=False):
    src_file_path = args.eval_src_file if evaluate else args.train_src_file
    print(f"Create TextDataset using {src_file_path}")
    dataset = TextDataset(tokenizer, args, file_path=src_file_path, block_size=args.block_size)

    # Unknown issues have been reported around not being able to handle incomplete batches (e.g. w/ older CUDA 9.2)
    # Below is a workaround in case you encounter this issue.
    # Alternatively, --nocuda could avoid this issue too.
    # Comment out the following if you do not encounuter this issue or if you are not using any GPU.
    n = len(dataset) % args.per_gpu_train_batch_size
    if n != 0:
        print("Truncating from %d examples" % len(dataset.examples))
        dataset.examples = dataset.examples.iloc[:-n]
        print("Truncating to %d examples" % len(dataset.examples))
    return dataset


def _sorted_checkpoints(args, checkpoint_prefix="checkpoint", use_mtime=False) -> List[str]:
    ordering_and_checkpoint_path = []

    glob_checkpoints = glob.glob(os.path.join(args.output_dir, "{}-*".format(checkpoint_prefix)))

    for path in glob_checkpoints:
        if use_mtime:
            ordering_and_checkpoint_path.append((os.path.getmtime(path), path))
        else:
            regex_match = re.match(".*{}-([0-9]+)".format(checkpoint_prefix), path)
            if regex_match and regex_match.groups():
                ordering_and_checkpoint_path.append((int(regex_match.groups()[0]), path))

    checkpoints_sorted = sorted(ordering_and_checkpoint_path)
    checkpoints_sorted = [checkpoint[1] for checkpoint in checkpoints_sorted]
    return checkpoints_sorted


def _rotate_checkpoints(args, checkpoint_prefix="checkpoint", use_mtime=False) -> None:
    if not args.save_total_limit or args.save_total_limit <= 0:
        return

    checkpoints_sorted = _sorted_checkpoints(args, checkpoint_prefix, use_mtime)
    if len(checkpoints_sorted) <= args.save_total_limit:
        return

    number_of_checkpoints_to_delete = max(0, len(checkpoints_sorted) - args.save_total_limit)
    checkpoints_to_be_deleted = checkpoints_sorted[:number_of_checkpoints_to_delete]
    for checkpoint in checkpoints_to_be_deleted:
        logger.info("Deleting older checkpoint [{}] due to args.save_total_limit".format(checkpoint))
        shutil.rmtree(checkpoint)


def augment_src_with_prev_slots(
    src_lines: List[str],
    prev_slots: List[Dict[str, str]],
    history_slots: List[str],
    batch_size: int,
) -> None:
    for bs_idx in range(min(batch_size, len(src_lines))):
        for prev_slot in history_slots:
            if prev_slot not in prev_slots[bs_idx]:
                continue
            if prev_slots[bs_idx][prev_slot].strip() == "Not mentioned":
                continue
            desc = SLOT_VALUE_DESC[prev_slot].format(value=prev_slots[bs_idx][prev_slot])
            src_lines[bs_idx] += f" {desc}"


def run_main_slot_loop(
    args,
    model,
    tokenizer: PreTrainedTokenizer,
    slots: List[str],
    inputs: Dict[str, Tuple[List[str], List[str]]],
    prev_slots: List[Dict[str, str]],
    is_train: bool,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    losses: List[torch.Tensor] = []
    lm_losses: List[torch.Tensor] = []

    generation_kwargs = {"min_length": -1, "top_k": 0.0, "top_p": 1.0, "do_sample": True}
    if not is_train:
        generation_kwargs["pad_token_id"] = tokenizer.pad_token_id

    for s_idx, slot in enumerate(slots):
        src_lines, tgt_lines = inputs[slot]
        if s_idx > 0:
            history_slots = slots[:s_idx]
            if is_train:
                try:
                    augment_src_with_prev_slots(
                        src_lines, prev_slots, history_slots, args.train_batch_size
                    )
                except IndexError:
                    logger.warning(f"IndexError: {len(src_lines)}, {args.train_batch_size}")
            else:
                augment_src_with_prev_slots(
                    src_lines, prev_slots, history_slots, args.train_batch_size
                )

        slot_input_ids = tokenize_and_pad(tokenizer, src_lines, args.block_size, args.device)
        slot_labels = tokenize_and_pad(tokenizer, tgt_lines, args.block_size, args.device)

        loss = model(slot_input_ids, labels=slot_labels)[0]

        generate_fn = model.module.generate if args.n_gpu > 1 else model.generate
        pred_value_tensor = generate_fn(slot_input_ids, **generation_kwargs)
        pred_value = tokenizer.batch_decode(pred_value_tensor, skip_special_tokens=True)

        del slot_input_ids, slot_labels

        if slot != "system response":
            losses.append(loss)
        else:
            lm_losses.append(loss)

        # Update
        if is_train:
            for i in range(min(args.train_batch_size, len(src_lines))):
                try:
                    prev_slots[i][slot] = pred_value[i]
                except IndexError:
                    logger.warning(f"IndexError: {len(src_lines)}, {args.train_batch_size}")
        else:
            for i in range(args.train_batch_size):
                prev_slots[i][slot] = pred_value[i]

    return losses, lm_losses


def run_aux_slot_loop(
    args,
    model,
    tokenizer: PreTrainedTokenizer,
    aux_inputs: Dict[str, Tuple[List[str], List[str]]],
) -> List[torch.Tensor]:
    aux_losses: List[torch.Tensor] = []
    for task in aux_inputs.keys():
        src_lines, tgt_lines = aux_inputs[task]
        slot_input_ids = tokenize_and_pad(tokenizer, src_lines, args.block_size, args.device)
        slot_labels = tokenize_and_pad(tokenizer, tgt_lines, args.block_size, args.device)
        loss = model(slot_input_ids, labels=slot_labels)[0]
        del slot_input_ids, slot_labels
        aux_losses.append(loss)
    return aux_losses


def build_inputs_dict(batch: Dict[str, List]) -> Dict[str, Tuple[List[str], List[str]]]:
    return {
        "event": (batch["event_input"], batch["event_target"]),
        "thought": (batch["thought_input"], batch["thought_target"]),
        "symptoms": (batch["symp_input"], batch["symp_target"]),
        "cognitive distortion": (batch["dist_input"], batch["dist_target"]),
        "client cognitive distortion": (batch["udist_input"], batch["udist_target"]),
        "system response": (batch["dia_input"], batch["dia_target"]),
    }


def build_aux_inputs_dict(batch: Dict[str, List]) -> Dict[str, Tuple[List[str], List[str]]]:
    return {
        "event": (batch["aux_event_input"], batch["aux_event_target"]),
        "thought": (batch["aux_thought_input"], batch["aux_thought_target"]),
        "symptoms": (batch["aux_symp_input"], batch["aux_symp_target"]),
        "cognitive distortion": (batch["aux_dist_input"], batch["aux_dist_target"]),
        "client cognitive distortion": (batch["aux_udist_input"], batch["aux_udist_target"]),
    }


def train(args, train_dataset, model: PreTrainedModel, tokenizer: PreTrainedTokenizer) -> Tuple[int, float]:
    """Train the model"""
    if args.local_rank in [-1, 0]:
        tb_writer = SummaryWriter()

    args.train_batch_size = args.per_gpu_train_batch_size * max(1, args.n_gpu)

    train_sampler = RandomSampler(train_dataset) if args.local_rank == -1 else DistributedSampler(train_dataset)
    train_dataloader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        batch_size=args.train_batch_size,
        collate_fn=collate_fn,
    )

    if args.max_steps > 0:
        t_total = args.max_steps
        args.num_train_epochs = args.max_steps // (len(train_dataloader) // args.gradient_accumulation_steps) + 1
    else:
        t_total = len(train_dataloader) // args.gradient_accumulation_steps * args.num_train_epochs

    model = model.module if hasattr(model, "module") else model  # Take care of distributed/parallel training
    model.resize_token_embeddings(len(tokenizer))

    # Prepare optimizer and schedule (linear warmup and decay)
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=t_total
    )

    # Check if saved optimizer or scheduler states exist
    if (
        args.model_name_or_path
        and os.path.isfile(os.path.join(args.model_name_or_path, "optimizer.pt"))
        and os.path.isfile(os.path.join(args.model_name_or_path, "scheduler.pt"))
    ):
        optimizer.load_state_dict(torch.load(os.path.join(args.model_name_or_path, "optimizer.pt")))
        scheduler.load_state_dict(torch.load(os.path.join(args.model_name_or_path, "scheduler.pt")))

    if args.fp16:
        try:
            from apex import amp
        except ImportError:
            raise ImportError("Please install apex from https://www.github.com/nvidia/apex to use fp16 training.")
        model, optimizer = amp.initialize(model, optimizer, opt_level=args.fp16_opt_level)

    # multi-gpu training (should be after apex fp16 initialization)
    if args.n_gpu > 1:
        model = torch.nn.DataParallel(model)

    # Distributed training (should be after apex fp16 initialization)
    if args.local_rank != -1:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.local_rank], output_device=args.local_rank, find_unused_parameters=True
        )

    # Train!
    logger.info("***** Running training *****")
    logger.info("  Num examples = %d", len(train_dataset))
    logger.info("  Num Epochs = %d", args.num_train_epochs)
    logger.info("  Instantaneous batch size per GPU = %d", args.per_gpu_train_batch_size)
    logger.info(
        "  Total train batch size (w. parallel, distributed & accumulation) = %d",
        args.train_batch_size
        * args.gradient_accumulation_steps
        * (torch.distributed.get_world_size() if args.local_rank != -1 else 1),
    )
    logger.info("  Gradient Accumulation steps = %d", args.gradient_accumulation_steps)
    logger.info("  Total optimization steps = %d", t_total)

    global_step = 0
    epochs_trained = 0
    steps_trained_in_current_epoch = 0
    # Check if continuing training from a checkpoint
    if args.model_name_or_path and os.path.exists(args.model_name_or_path):
        try:
            checkpoint_suffix = args.model_name_or_path.split("-")[-1].split("/")[0]
            global_step = int(checkpoint_suffix)
            epochs_trained = global_step // (len(train_dataloader) // args.gradient_accumulation_steps)
            steps_trained_in_current_epoch = global_step % (
                len(train_dataloader) // args.gradient_accumulation_steps
            )

            logger.info("  Continuing training from checkpoint, will skip to saved global_step")
            logger.info("  Continuing training from epoch %d", epochs_trained)
            logger.info("  Continuing training from global step %d", global_step)
            logger.info("  Will skip the first %d steps in the first epoch", steps_trained_in_current_epoch)
        except ValueError:
            logger.info("  Starting fine-tuning.")

    tr_loss, logging_loss = 0.0, 0.0

    model.zero_grad()
    train_iterator = trange(
        epochs_trained, int(args.num_train_epochs), desc="Epoch", disable=args.local_rank not in [-1, 0]
    )
    set_seed(args)  # Added here for reproducibility
    slots = get_slot_order(args, SLOT_ORDER_DEFAULT, SLOT_ORDER_RANDOM_SHUFFLED)

    for _ in train_iterator:
        epoch_iterator = tqdm(train_dataloader, desc="Iteration", disable=True)
        for step, batch in enumerate(epoch_iterator):
            # Skip past any already trained steps if resuming training
            if steps_trained_in_current_epoch > 0:
                steps_trained_in_current_epoch -= 1
                continue

            inputs = build_inputs_dict(batch)
            aux_inputs = build_aux_inputs_dict(batch)

            prev_slots = [dict() for _ in range(args.train_batch_size)]

            model.train()
            losses, lm_losses = run_main_slot_loop(
                args, model, tokenizer, slots, inputs, prev_slots, is_train=True
            )

            main_loss = reduce_and_sum(losses, args.n_gpu) + args.gamma * reduce_and_sum(lm_losses, args.n_gpu)
            del losses, lm_losses

            aux_losses = run_aux_slot_loop(args, model, tokenizer, aux_inputs)
            aux_loss = reduce_and_sum(aux_losses, args.n_gpu)
            del aux_losses

            loss = main_loss + args.alpha * aux_loss

            if args.gradient_accumulation_steps > 1:
                loss = loss / args.gradient_accumulation_steps

            if args.fp16:
                with amp.scale_loss(loss, optimizer) as scaled_loss:
                    scaled_loss.backward()
            else:
                loss.backward()

            tr_loss += loss.item()
            if (step + 1) % args.gradient_accumulation_steps == 0:
                if args.fp16:
                    torch.nn.utils.clip_grad_norm_(amp.master_params(optimizer), args.max_grad_norm)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()  # Update learning rate schedule
                model.zero_grad()
                global_step += 1

                if args.local_rank in [-1, 0] and args.logging_steps > 0 and global_step % args.logging_steps == 0:
                    # Log metrics
                    if (
                        args.local_rank == -1 and args.evaluate_during_training
                    ):  # Only evaluate when single GPU otherwise metrics may not average well
                        results = evaluate(args, model, tokenizer)
                        for key, value in results.items():
                            logger.info(f"Eval_{key}: {value}, global_step: {global_step}")

                    logger.info(f"lr: {scheduler.get_lr()[0]}, global_step: {global_step}")
                    logger.info(f"loss: {(tr_loss - logging_loss) / args.logging_steps}, global_step: {global_step}")

                    logging_loss = tr_loss

                if args.local_rank in [-1, 0] and args.save_steps > 0 and global_step % args.save_steps == 0:
                    checkpoint_prefix = "checkpoint"
                    output_dir = os.path.join(args.output_dir, "{}-{}".format(checkpoint_prefix, global_step))
                    os.makedirs(output_dir, exist_ok=True)
                    model_to_save = model.module if hasattr(model, "module") else model
                    model_to_save.save_pretrained(output_dir)
                    tokenizer.save_pretrained(output_dir)

                    torch.save(args, os.path.join(output_dir, "training_args.bin"))
                    logger.info("Saving model checkpoint to %s", output_dir)

                    _rotate_checkpoints(args, checkpoint_prefix)

                    torch.save(optimizer.state_dict(), os.path.join(output_dir, "optimizer.pt"))
                    torch.save(scheduler.state_dict(), os.path.join(output_dir, "scheduler.pt"))
                    logger.info("Saving optimizer and scheduler states to %s", output_dir)

            if args.max_steps > 0 and global_step > args.max_steps:
                epoch_iterator.close()
                break
        if args.max_steps > 0 and global_step > args.max_steps:
            train_iterator.close()
            break

    if args.local_rank in [-1, 0]:
        tb_writer.close()

    return global_step, tr_loss / global_step


def evaluate(args, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, prefix="") -> Dict:
    # Loop to handle MNLI double evaluation (matched, mis-matched)
    eval_output_dir = args.output_dir

    eval_dataset = load_and_cache_examples(args, tokenizer, evaluate=True)

    if args.local_rank in [-1, 0]:
        os.makedirs(eval_output_dir, exist_ok=True)

    args.eval_batch_size = args.per_gpu_eval_batch_size * max(1, args.n_gpu)

    eval_sampler = SequentialSampler(eval_dataset)
    eval_dataloader = DataLoader(
        eval_dataset,
        sampler=eval_sampler,
        batch_size=args.eval_batch_size,
        collate_fn=collate_fn,
    )

    # multi-gpu evaluate
    if args.n_gpu > 1:
        model = torch.nn.DataParallel(model)

    # Eval!
    logger.info("***** Running evaluation {} *****".format(prefix))
    logger.info("  Num examples = %d", len(eval_dataset))
    logger.info("  Batch size = %d", args.eval_batch_size)
    eval_loss = 0.0
    nb_eval_steps = 0
    model.eval()

    slots = get_slot_order(args, SLOT_ORDER_DEFAULT, SLOT_ORDER_RANDOM_SHUFFLED)

    for batch in tqdm(eval_dataloader, desc="Evaluating"):
        inputs = build_inputs_dict(batch)
        aux_inputs = build_aux_inputs_dict(batch)

        prev_slots = [dict() for _ in range(args.train_batch_size)]

        losses, lm_losses = run_main_slot_loop(args, model, tokenizer, slots, inputs, prev_slots, is_train=False)

        lm_loss = reduce_and_sum(losses, args.n_gpu) + args.gamma * reduce_and_sum(lm_losses, args.n_gpu)
        del losses, lm_losses

        aux_losses = run_aux_slot_loop(args, model, tokenizer, aux_inputs)
        aux_loss = reduce_and_sum(aux_losses, args.n_gpu)
        del aux_losses

        eval_loss += lm_loss.mean().item() + args.alpha * aux_loss.mean().item()

        nb_eval_steps += 1

    eval_loss = eval_loss / nb_eval_steps
    perplexity = torch.exp(torch.tensor(eval_loss))

    result = {"perplexity": perplexity}

    output_eval_file = os.path.join(eval_output_dir, prefix, "eval_results.txt")
    with open(output_eval_file, "w") as writer:
        logger.info("***** Eval results {} *****".format(prefix))
        for key in sorted(result.keys()):
            logger.info("  %s = %s", key, str(result[key]))
            writer.write("%s = %s\n" % (key, str(result[key])))

    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()

    # Required parameters
    parser.add_argument(
        "--train_src_file",
        default=None,
        type=str,
        required=True,
        help="The input training data file (a text file).",
    )
    parser.add_argument(
        "--train_tgt_file",
        default=None,
        type=str,
        required=False,
        help="The input training data file (a text file).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        required=True,
        help="The model architecture to be trained or fine-tuned.",
    )
    parser.add_argument("--random_slot_order", action="store_true")

    # Other parameters
    parser.add_argument(
        "--eval_src_file",
        default=None,
        type=str,
        help="An optional input evaluation data file to evaluate the perplexity on (a text file).",
    )
    parser.add_argument(
        "--eval_tgt_file",
        default=None,
        type=str,
        help="An optional input evaluation data file to evaluate the perplexity on (a text file).",
    )
    parser.add_argument(
        "--line_by_line",
        action="store_true",
        help="Whether distinct lines of text in the dataset are to be handled as distinct sequences.",
    )
    parser.add_argument(
        "--should_continue",
        action="store_true",
        help="Whether to continue from latest checkpoint in output_dir",
    )
    parser.add_argument(
        "--model_name_or_path",
        default=None,
        type=str,
        help="The model checkpoint for weights initialization. Leave None if you want to train a model from scratch.",
    )
    parser.add_argument(
        "--mlm",
        action="store_true",
        help="Train with masked-language modeling loss instead of language modeling.",
    )
    parser.add_argument(
        "--mlm_probability",
        type=float,
        default=0.15,
        help="Ratio of tokens to mask for masked language modeling loss",
    )
    parser.add_argument(
        "--config_name",
        default=None,
        type=str,
        help="Optional pretrained config name or path if not the same as model_name_or_path. If both are None, initialize a new config.",
    )
    parser.add_argument(
        "--tokenizer_name",
        default=None,
        type=str,
        help="Optional pretrained tokenizer name or path if not the same as model_name_or_path. If both are None, initialize a new tokenizer.",
    )
    parser.add_argument(
        "--add_special_tokens",
        default=None,
        type=str,
        help="Optional file containing a JSON dictionary of special tokens that should be added to the tokenizer.",
    )
    parser.add_argument(
        "--cache_dir",
        default=None,
        type=str,
        help="Optional directory to store the pre-trained models downloaded from s3 (instead of the default one)",
    )
    parser.add_argument(
        "--block_size",
        default=-1,
        type=int,
        help="Optional input sequence length after tokenization."
        "The training dataset will be truncated in block of this size for training."
        "Default to the model max input length for single sentence inputs (take into account special tokens).",
    )
    parser.add_argument("--do_train", action="store_true", help="Whether to run training.")
    parser.add_argument("--do_eval", action="store_true", help="Whether to run eval on the dev set.")
    parser.add_argument("--random_shuffled", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument(
        "--evaluate_during_training",
        action="store_true",
        help="Run evaluation during training at each logging step.",
    )
    parser.add_argument(
        "--per_gpu_train_batch_size",
        default=4,
        type=int,
        help="Batch size per GPU/CPU for training.",
    )
    parser.add_argument(
        "--per_gpu_eval_batch_size",
        default=4,
        type=int,
        help="Batch size per GPU/CPU for evaluation.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--learning_rate",
        default=5e-5,
        type=float,
        help="The initial learning rate for Adam.",
    )
    parser.add_argument("--alpha", default=0.7, type=float)
    parser.add_argument("--gamma", default=1.0, type=float)
    parser.add_argument("--weight_decay", default=0.0, type=float, help="Weight decay if we apply some.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float, help="Epsilon for Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument(
        "--num_train_epochs",
        default=1.0,
        type=float,
        help="Total number of training epochs to perform.",
    )
    parser.add_argument(
        "--max_steps",
        default=-1,
        type=int,
        help="If > 0: set total number of training steps to perform. Override num_train_epochs.",
    )
    parser.add_argument("--warmup_steps", default=0, type=int, help="Linear warmup over warmup_steps.")
    parser.add_argument("--logging_steps", type=int, default=500, help="Log every X updates steps.")
    parser.add_argument(
        "--save_steps",
        type=int,
        default=500,
        help="Save checkpoint every X updates steps.",
    )
    parser.add_argument(
        "--save_total_limit",
        type=int,
        default=None,
        help="Limit the total amount of checkpoints, delete the older checkpoints in the output_dir, does not delete by default",
    )
    parser.add_argument(
        "--eval_all_checkpoints",
        action="store_true",
        help="Evaluate all checkpoints starting with the same prefix as model_name_or_path ending and ending with step number",
    )
    parser.add_argument("--no_cuda", action="store_true", help="Avoid using CUDA when available")
    parser.add_argument(
        "--overwrite_output_dir",
        action="store_true",
        help="Overwrite the content of the output directory",
    )
    parser.add_argument(
        "--overwrite_cache",
        action="store_true",
        help="Overwrite the cached training and evaluation sets",
    )
    parser.add_argument("--seed", type=int, default=42, help="random seed for initialization")
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Whether to use 16-bit (mixed) precision (through NVIDIA apex) instead of 32-bit",
    )
    parser.add_argument(
        "--fp16_opt_level",
        type=str,
        default="O1",
        help="For fp16: Apex AMP optimization level selected in ['O0', 'O1', 'O2', and 'O3']."
        "See details at https://nvidia.github.io/apex/amp.html",
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument("--server_ip", type=str, default="", help="For distant debugging.")
    parser.add_argument("--server_port", type=str, default="", help="For distant debugging.")
    return parser


def validate_args(args) -> None:
    if args.model_type in ["bert", "roberta", "distilbert", "camembert"] and not args.mlm:
        raise ValueError(
            "BERT and RoBERTa-like models do not have LM heads but masked LM heads. They must be run using the --mlm "
            "flag (masked language modeling)."
        )
    if args.eval_src_file is None and args.do_eval:
        raise ValueError(
            "Cannot do evaluation without an evaluation data file. Either supply a file to --eval_src_file "
            "or remove the --do_eval argument."
        )
    if args.should_continue:
        sorted_checkpoints = _sorted_checkpoints(args)
        if len(sorted_checkpoints) == 0:
            raise ValueError("Used --should_continue but no checkpoint was found in --output_dir.")
        args.model_name_or_path = sorted_checkpoints[-1]

    if (
        os.path.exists(args.output_dir)
        and os.listdir(args.output_dir)
        and args.do_train
        and not args.overwrite_output_dir
        and not args.should_continue
    ):
        raise ValueError(
            "Output directory ({}) already exists and is not empty. Use --overwrite_output_dir to overcome.".format(
                args.output_dir
            )
        )


def setup_device(args) -> None:
    if args.local_rank == -1 or args.no_cuda:
        device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
        args.n_gpu = 0 if args.no_cuda else torch.cuda.device_count()
    else:  # Initializes the distributed backend which will take care of sychronizing nodes/GPUs
        torch.cuda.set_device(args.local_rank)
        device = torch.device("cuda", args.local_rank)
        torch.distributed.init_process_group(backend="nccl")
        args.n_gpu = 1
    args.device = device


def load_config_and_tokenizer(args):
    if args.config_name:
        config = AutoConfig.from_pretrained(args.config_name, cache_dir=args.cache_dir)
    elif args.model_name_or_path:
        config = AutoConfig.from_pretrained(args.model_name_or_path, cache_dir=args.cache_dir)
    else:
        raise ValueError(
            "You are instantiating a new config instance from scratch. This is not supported, but you can do it "
            "from another script, save it, and load it from here, using --config_name"
        )

    if args.tokenizer_name:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name, cache_dir=args.cache_dir)
    elif args.model_name_or_path:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, cache_dir=args.cache_dir)
    else:
        raise ValueError(
            "You are instantiating a new tokenizer from scratch. This is not supported, but you can do it from "
            "another script, save it, and load it from here, using --tokenizer_name"
        )

    if args.add_special_tokens:
        if not os.path.exists(args.add_special_tokens):
            raise ValueError("Additional special tokens file {args.add_special_tokens} not found}")
        with open(args.add_special_tokens, "rb") as handle:
            special_tokens_dict = json.load(handle)
        num_added_toks = tokenizer.add_special_tokens(special_tokens_dict)
        logger.info(f"Added {num_added_toks} tokens")
        logger.info(f"All special tokens: {tokenizer.all_special_tokens}")

    return config, tokenizer


def main():
    args = build_arg_parser().parse_args()
    validate_args(args)

    # Setup distant debugging if needed
    if args.server_ip and args.server_port:
        # Distant debugging - see https://code.visualstudio.com/docs/python/debugging#_attach-to-a-local-script
        import ptvsd

        print("Waiting for debugger attach")
        ptvsd.enable_attach(address=(args.server_ip, args.server_port), redirect_output=True)
        ptvsd.wait_for_attach()

    setup_device(args)

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if args.local_rank in [-1, 0] else logging.WARN,
    )
    logger.warning(
        "Process rank: %s, device: %s, n_gpu: %s, distributed training: %s, 16-bits training: %s",
        args.local_rank,
        args.device,
        args.n_gpu,
        bool(args.local_rank != -1),
        args.fp16,
    )

    set_seed(args)

    # Load pretrained model and tokenizer
    if args.local_rank not in [-1, 0]:
        torch.distributed.barrier()  # Barrier to make sure only the first process in distributed training download model & vocab

    config, tokenizer = load_config_and_tokenizer(args)

    if args.block_size <= 0:
        args.block_size = tokenizer.model_max_length
        # Our input block size will be the max possible for the model
    else:
        args.block_size = min(args.block_size, tokenizer.model_max_length)

    if args.model_name_or_path:
        model = AutoModelWithLMHead.from_pretrained(
            args.model_name_or_path,
            from_tf=bool(".ckpt" in args.model_name_or_path),
            config=config,
            cache_dir=args.cache_dir,
        )
    else:
        logger.info("Training new model from scratch")
        model = AutoModelWithLMHead.from_config(config)

    # ensure model aligns with any addition of special tokens
    # (unclear if this step is needed for a new model)
    if args.add_special_tokens:
        model.resize_token_embeddings(len(tokenizer))

    model.to(args.device)

    if args.local_rank == 0:
        torch.distributed.barrier()  # End of barrier to make sure only the first process in distributed training download model & vocab

    logger.info("Training/evaluation parameters %s", args)

    # Training
    if args.do_train:
        if args.local_rank not in [-1, 0]:
            torch.distributed.barrier()  # Barrier to make sure only the first process in distributed training process the dataset, and the others will use the cache

        train_dataset = load_and_cache_examples(args, tokenizer, evaluate=False)

        if args.local_rank == 0:
            torch.distributed.barrier()

        global_step, tr_loss = train(args, train_dataset, model, tokenizer)
        logger.info(" global_step = %s, average loss = %s", global_step, tr_loss)

    # Saving best-practices: if you use save_pretrained for the model and tokenizer, you can reload them using from_pretrained()
    if args.do_train and (args.local_rank == -1 or torch.distributed.get_rank() == 0):
        if args.local_rank in [-1, 0]:
            os.makedirs(args.output_dir, exist_ok=True)

        logger.info("Saving model checkpoint to %s", args.output_dir)
        model_to_save = model.module if hasattr(model, "module") else model
        model_to_save.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)

        torch.save(args, os.path.join(args.output_dir, "training_args.bin"))

        # Load a trained model and vocabulary that you have fine-tuned
        model = AutoModelWithLMHead.from_pretrained(args.output_dir)
        tokenizer = AutoTokenizer.from_pretrained(args.output_dir)
        model.to(args.device)

    # Evaluation
    results = {}
    if args.do_eval and args.local_rank in [-1, 0]:
        checkpoints = [args.output_dir]
        if args.eval_all_checkpoints:
            checkpoints = [
                os.path.dirname(c)
                for c in sorted(glob.glob(args.output_dir + "/**/" + WEIGHTS_NAME, recursive=True))
            ]
            logging.getLogger("transformers.modeling_utils").setLevel(logging.WARN)  # Reduce logging
        logger.info("Evaluate the following checkpoints: %s", checkpoints)
        for checkpoint in checkpoints:
            global_step = checkpoint.split("-")[-1] if len(checkpoints) > 1 else ""
            prefix = checkpoint.split("/")[-1] if checkpoint.find("checkpoint") != -1 else ""

            model = AutoModelWithLMHead.from_pretrained(checkpoint)
            model.to(args.device)
            result = evaluate(args, model, tokenizer, prefix=prefix)
            result = {k + "_{}".format(global_step): v for k, v in result.items()}
            results.update(result)

    return results


if __name__ == "__main__":
    main()
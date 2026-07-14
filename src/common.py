#!/usr/bin/env python3
# coding=utf-8

import random
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

MAX_LENGTH = int(10000)

TASK = {
    "dst": "dialogue state",
    "dst-aux": "question answering",
    "response": "system response",
}

SLOT_VALUE_DESC = {
    "event": "User experienced {value} on the verge of a panic attack.",
    "thought": "User thought '{value}' for the events that occurred before the panic attack ",
    "symptoms": "The seizure symptoms seen in users are {value}.",
    "cognitive distortion": "The types of cognitive distortions that users experience are {value}.",
    "client cognitive distortion": "The type of cognitive distortion judged by the user is {value}.",
    "system response": "",
}

QUESTION_SET = {
    "event": "What happened right before the user had a panic attack?",
    "thought": "How did the user interpret the events that occurred immediately before the panic attack?",
    "symptoms": "What symptoms did the user experience during a panic attack?",
    "cognitive distortion": "What types of cognitive distortions do users experience?",
    "client cognitive distortion": "What types of cognitive distortions do users judge themselves to have?",
    "system response": "What is the most appropriate response to a user utterance?",
}

AUX_QUESTION_SET = {
    "event": "Did the user's last utterance mention the events immediately prior to the panic attack?",
    "thought": "Does the user's last utterance mention any interpretation of the events preceding the panic attack?",
    "symptoms": "Did the user's last utterance mention seizure symptoms?",
    "cognitive distortion": "Can you know about the type of cognitive distortion the user experiences from the user's last utterance?",
    "client cognitive distortion": "Can a user's last utterance tell us what type of cognitive distortion the user has self-determined?",
}


def set_seed(args) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if getattr(args, "n_gpu", 0) > 0:
        torch.cuda.manual_seed_all(args.seed)


def adjust_length_to_model(length: int, max_sequence_length: int) -> int:
    if length < 0 and max_sequence_length > 0:
        length = max_sequence_length
    elif 0 < max_sequence_length < length:
        length = max_sequence_length  # No generation bigger than model size
    elif length < 0:
        length = MAX_LENGTH
    return length


def get_slot_order(args, default_order: Sequence[str], shuffled_order: Sequence[str]) -> List[str]:
    slots = list(shuffled_order if args.random_shuffled else default_order)
    if args.reverse:
        slots = slots[::-1]
    return slots


def resolve_context_for_generate(row) -> Tuple[str, str]:
    try:
        context = row["context"].strip()
        question_for_response = "What is the most appropriate system response to a user's last utterance?"
    except (AttributeError, KeyError, TypeError):
        context = "None"
        question_for_response = "Start asking questions about the patient\u2019s experience"

    context = context if context.strip() != "" else "None"
    return context, question_for_response


def resolve_context_for_lm(sample) -> Tuple[str, str]:
    try:
        context = sample["context"].strip()
        question_for_response = "What is the most appropriate system response to a user's last utterance?"
    except (AttributeError, KeyError, TypeError):
        context = "None"
        question_for_response = "Start asking questions about the patient\u2019s experience"

    return context, question_for_response


def tokenize_and_pad(tokenizer, lines: List[str], block_size: int, device) -> torch.Tensor:
    encoded = tokenizer.batch_encode_plus(lines, add_special_tokens=True, max_length=block_size)["input_ids"]
    tensors = [torch.tensor(x, dtype=torch.long) for x in encoded]
    if tokenizer.pad_token is None:
        padded = pad_sequence(tensors, batch_first=True)
    else:
        padded = pad_sequence(tensors, batch_first=True, padding_value=tokenizer.pad_token_id)
    return padded.to(device)


def reduce_and_sum(loss_list: List[torch.Tensor], n_gpu: int):
    if n_gpu > 1:
        return sum(l.mean() for l in loss_list)
    return sum(loss_list)
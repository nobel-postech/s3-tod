#!/usr/bin/env python3
# coding=utf-8

import argparse
import logging
import os
from ast import literal_eval
from typing import Dict, List

import pandas as pd
import torch
from tqdm import tqdm
from transformers import T5ForConditionalGeneration, T5Tokenizer

from common import (
    QUESTION_SET,
    SLOT_VALUE_DESC,
    TASK,
    adjust_length_to_model,
    get_slot_order,
    resolve_context_for_generate,
    set_seed,
)

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

DEFAULT_SLOT_ORDER = [
    "event",
    "thought",
    "symptoms",
    "cognitive distortion",
    "user cognitive distortion",
    "system response",
]
RANDOM_SHUFFLED_SLOT_ORDER = [
    "system response",
    "cognitive distortion",
    "thought",
    "event",
    "symptoms",
    "user cognitive distortion",
]


def generate_t5(
    args: argparse.Namespace,
    model: T5ForConditionalGeneration,
    tokenizer: T5Tokenizer,
    prompt_text: str,
) -> str:
    encoded_prompt = tokenizer.encode(
        prompt_text, add_special_tokens=True, return_tensors="pt"
    )
    encoded_prompt = encoded_prompt.to(args.device)
    output_sequences = model.generate(
        input_ids=encoded_prompt,
        max_length=args.length,
        temperature=args.temperature,
        top_k=args.k,
        top_p=args.p,
        repetition_penalty=args.repetition_penalty,
        do_sample=True,
        num_return_sequences=args.num_return_sequences,
    )
    text = tokenizer.decode(
        output_sequences.squeeze(), clean_up_tokenization_spaces=True
    )
    text = text[: text.find(args.stop_token) if args.stop_token else None]
    return text


def build_prompt(slot: str, context: str, question_for_response: str) -> str:
    if slot != "system response":
        return f"task: {TASK['dst']} || context: {context} || question: {QUESTION_SET[slot]}"
    return f"task: {TASK['response']} || context: {context} || question: {question_for_response}"


def augment_prompt_with_history(
    prompt_text: str, prev_slot_value: Dict[str, str], history_slots: List[str]
) -> str:
    for s in history_slots:
        if prev_slot_value[s].strip() == "Not mentioned":
            continue
        desc = SLOT_VALUE_DESC[s].format(value=prev_slot_value[s])
        prompt_text += f" {desc}"
    return prompt_text


def generate_for_row(
    args: argparse.Namespace,
    model: T5ForConditionalGeneration,
    tokenizer: T5Tokenizer,
    row_idx: int,
    row: pd.Series,
    slots: List[str],
) -> List[Dict]:
    context, question_for_response = resolve_context_for_generate(row)
    response = row["response"].strip()
    bs = row["belief_state"]

    prev_slot_value: Dict[str, str] = {}
    rows_out: List[Dict] = []

    for s_idx, slot in enumerate(slots):
        prompt_text = build_prompt(slot, context, question_for_response)
        if s_idx > 0:
            prompt_text = augment_prompt_with_history(prompt_text, prev_slot_value, slots[:s_idx])

        text = generate_t5(args, model, tokenizer=tokenizer, prompt_text=prompt_text)
        text = text.replace("<pad>", "").strip()
        prev_slot_value[slot] = text
        print(f"slot: {slot} || {text}")

        target = response if slot == "system response" else f"{bs[slot]}" if slot in bs else "Not mentioned"

        rows_out.append(
            {
                "idx": row_idx,
                "context": context,
                "slot": slot,
                "target": target,
                "prompt_text": prompt_text,
                "result": text,
            }
        )
    return rows_out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_name_or_path",
        default=None,
        type=str,
        required=True,
        help="Path to pre-trained model or shortcut name",
    )
    parser.add_argument(
        "--prompts_from_file",
        type=str,
        required=True,
        help="read prompts from a file and generate, overrides any prompt given on the command line",
    )
    parser.add_argument("--length", type=int, default=100)
    parser.add_argument(
        "--stop_token",
        type=str,
        default=None,
        help="Token at which text generation is stopped",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="temperature of 1.0 has no effect, lower tend toward greedy sampling",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.0,
        help="primarily useful for CTRL model; in that case, use 1.2",
    )
    parser.add_argument("--k", type=int, default=0)
    parser.add_argument("--p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42, help="random seed for initialization")
    parser.add_argument("--no_cuda", action="store_true", help="Avoid using CUDA when available")
    parser.add_argument(
        "--num_return_sequences",
        type=int,
        default=1,
        help="The number of samples to generate.",
    )
    parser.add_argument(
        "--path_output",
        type=str,
        default=None,
        help="Path to output predictions in a line separated text file.",
    )
    parser.add_argument("--random_shuffled", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    return parser


def load_model_and_tokenizer(args: argparse.Namespace):
    tokenizer = T5Tokenizer.from_pretrained(args.model_name_or_path)
    model = T5ForConditionalGeneration.from_pretrained(args.model_name_or_path)
    model.to(args.device)
    model.eval()
    model.zero_grad()

    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    return model, tokenizer


def save_results(args: argparse.Namespace, data_rows: List[Dict]) -> pd.DataFrame:
    results = pd.DataFrame(data_rows)
    results["result"] = results["result"].apply(lambda x: x.replace("<pad>", "").strip())

    if args.path_output is not None:
        directory = os.path.dirname(args.path_output)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
        results.to_csv(args.path_output, index=False)

    return results


def main() -> pd.DataFrame:
    args = build_arg_parser().parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    args.n_gpu = 0 if args.no_cuda else torch.cuda.device_count()
    set_seed(args)

    if not os.path.exists(args.prompts_from_file):
        raise Exception(f"prompt file '{args.prompts_from_file}' not found")

    model, tokenizer = load_model_and_tokenizer(args)
    args.length = adjust_length_to_model(args.length, max_sequence_length=model.config.n_positions)
    logger.info(args)

    test_data = pd.read_csv(args.prompts_from_file, converters={"belief_state": literal_eval})
    slots = get_slot_order(args, DEFAULT_SLOT_ORDER, RANDOM_SHUFFLED_SLOT_ORDER)

    data_rows: List[Dict] = []
    with torch.no_grad():
        for i, row in tqdm(test_data.iterrows(), total=len(test_data)):
            data_rows.extend(generate_for_row(args, model, tokenizer, i, row, slots))

    return save_results(args, data_rows)


if __name__ == "__main__":
    main()
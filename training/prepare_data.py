"""Turn SQuAD v1.1 into input/target text pairs for answer-aware question generation.

The official train split is divided into train and validation by article title, and the
official validation split becomes the test set. Junk questions and duplicates are removed from
train and validation, never from test. Only text is saved: the tokenizer is used for
length statistics and to drop examples whose answer would be truncated.

Usage: uv run python training/prepare_data.py --mode {paragraph,window}
"""

import argparse
import json
import os
import random
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

# The Hugging Face libraries read these when imported, so they are set first, and the
# libraries are only imported inside the functions that need them.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import numpy as np

from mcqgen.context import answer_window
from mcqgen.qg_format import HL_TOKEN, highlight_answer

SQUAD = "rajpurkar/squad"
TOKENIZER = "google-t5/t5-small"
MAX_INPUT_TOKENS = 512
PERCENTILES = (50, 90, 95, 99)
FILTERED_SPLITS = ("train", "validation")  # Never the test set, to keep it comparable.
MIN_QUESTION_CHARS = 10
MIN_QUESTION_WORDS = 3
COLUMNS = ("id", "title", "input_text", "target_text", "answer_text")
BATCH_SIZE = 1000

Answer = tuple[str, int]
Row = dict[str, Any]


def repair_offset(context: str, text: str, start: int) -> int | None:
    """Return the valid offset of the answer closest to ``start``, or None if it is absent."""
    if not text.strip():
        return None
    if start >= 0 and context[start : start + len(text)] == text:
        return start
    occurrences = []
    position = context.find(text)
    while position != -1:
        occurrences.append(position)
        position = context.find(text, position + 1)
    return min(occurrences, key=lambda found: abs(found - start), default=None)


def valid_answers(row: Row, counts: Counter[str]) -> list[Answer]:
    """Return the row's answers with checked offsets, counting the fixed and unusable ones."""
    answers = []
    for text, start in zip(row["answers"]["text"], row["answers"]["answer_start"], strict=True):
        new_start = repair_offset(row["context"], text, start)
        if new_start is None:
            counts["answers_not_found"] += 1
            continue
        counts["answers_offset_fixed"] += new_start != start
        answers.append((text, new_start))
    return answers


def most_common_answer(answers: Sequence[Answer]) -> Answer:
    """Return the first answer having the most common text; ties go to the earliest text."""
    # most_common() keeps the insertion order of equal counts.
    best_text = Counter(text for text, _ in answers).most_common(1)[0][0]
    return next(answer for answer in answers if answer[0] == best_text)


def split_titles(
    titles: Iterable[str], val_fraction: float, seed: int
) -> tuple[set[str], set[str]]:
    """Divide the article titles at random into (train, validation) sets."""
    shuffled = sorted(set(titles))  # Sorted first, so that only the seed decides the order.
    if len(shuffled) < 2:
        raise ValueError("at least two titles are needed to make two splits")
    random.Random(seed).shuffle(shuffled)
    n_validation = min(max(round(len(shuffled) * val_fraction), 1), len(shuffled) - 1)
    return set(shuffled[n_validation:]), set(shuffled[:n_validation])


def split_by_title(rows: Iterable[Row], val_fraction: float, seed: int) -> dict[str, list[Row]]:
    """Divide rows into train and validation without sharing any article between them."""
    rows = list(rows)
    _, validation_titles = split_titles((row["title"] for row in rows), val_fraction, seed)
    splits: dict[str, list[Row]] = {"train": [], "validation": []}
    for row in rows:
        splits["validation" if row["title"] in validation_titles else "train"].append(row)
    return splits


def assert_no_title_overlap(splits: dict[str, list[Row]]) -> None:
    """Raise an AssertionError if an article title appears in more than one split."""
    owners: dict[str, str] = {}
    for name, rows in splits.items():
        for title in {row["title"] for row in rows}:
            # Raised explicitly because `python -O` removes assert statements.
            if title in owners:
                raise AssertionError(f"title {title!r} is in both {owners[title]} and {name}")
            owners[title] = name


def build_example(row: Row, answer: Answer, mode: str) -> Row:
    """Build the output columns of one question."""
    context, (text, start) = row["context"], answer
    if mode == "window":
        context, start = answer_window(context, start, start + len(text))
    return {
        "id": row["id"],
        "title": row["title"],
        "input_text": highlight_answer(context, text, start),
        "target_text": row["question"].strip(),
        "answer_text": text,
    }


def build_examples(rows: Iterable[Row], mode: str, counts: Counter[str]) -> list[Row]:
    """Build one example per question, dropping those whose answer is not in the context."""
    examples = []
    for row in rows:
        answers = valid_answers(row, counts)
        if answers:
            examples.append(build_example(row, most_common_answer(answers), mode))
        else:
            counts["dropped_answer_not_found"] += 1
    return examples


def is_junk_question(question: str) -> bool:
    """Tell whether a question is too short to be a real one."""
    return len(question) < MIN_QUESTION_CHARS or len(question.split()) < MIN_QUESTION_WORDS


def drop_junk_questions(examples: Iterable[Row], counts: Counter[str]) -> list[Row]:
    """Drop the examples whose target question is too short."""
    kept = []
    for example in examples:
        if is_junk_question(example["target_text"]):
            counts["dropped_junk_question"] += 1
        else:
            kept.append(example)
    return kept


def drop_duplicates(examples: Iterable[Row], counts: Counter[str]) -> list[Row]:
    """Keep only the first example of each identical (input_text, target_text) pair."""
    seen: set[tuple[str, str]] = set()
    kept = []
    for example in examples:
        pair = (example["input_text"], example["target_text"])
        if pair in seen:
            counts["dropped_duplicate"] += 1
        else:
            seen.add(pair)
            kept.append(example)
    return kept


def load_tokenizer() -> Any:
    """Load the T5 tokenizer with the highlight marker added as a special token."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    tokenizer.add_tokens([HL_TOKEN], special_tokens=True)
    return tokenizer


def tokenize(tokenizer: Any, texts: Sequence[str]) -> Iterable[list[int]]:
    """Yield the untruncated token ids of each text, including the final </s>."""
    for i in range(0, len(texts), BATCH_SIZE):
        # verbose=False: inputs over the model's maximum length are expected here.
        yield from tokenizer(list(texts[i : i + BATCH_SIZE]), verbose=False)["input_ids"]


def answer_is_truncated(input_ids: Sequence[int], hl_id: int) -> bool:
    """Tell whether truncating to MAX_INPUT_TOKENS would cut the highlighted answer.

    Truncation keeps MAX_INPUT_TOKENS - 1 tokens followed by </s>. The answer is intact only
    if its closing marker is among them.
    """
    if len(input_ids) <= MAX_INPUT_TOKENS:
        return False
    closing_marker = max(i for i, token in enumerate(input_ids) if token == hl_id)
    return closing_marker >= MAX_INPUT_TOKENS - 1


def length_summary(lengths: Sequence[int]) -> dict[str, float]:
    """Return the mean, percentiles and maximum of a list of token counts."""
    if not lengths:
        return {}
    summary = {"mean": round(float(np.mean(lengths)), 1)}
    summary |= {f"p{p}": round(float(np.percentile(lengths, p)), 1) for p in PERCENTILES}
    return summary | {"max": max(lengths)}


def drop_truncated(
    examples: list[Row], tokenizer: Any, counts: Counter[str]
) -> tuple[list[Row], dict[str, dict[str, float]]]:
    """Drop the examples whose answer would be truncated and measure the remaining ones."""
    hl_id = tokenizer.convert_tokens_to_ids(HL_TOKEN)
    kept, input_lengths = [], []
    all_ids = tokenize(tokenizer, [example["input_text"] for example in examples])
    for example, input_ids in zip(examples, all_ids, strict=True):
        counts["inputs_over_max_tokens"] += len(input_ids) > MAX_INPUT_TOKENS
        if answer_is_truncated(input_ids, hl_id):
            counts["dropped_answer_truncated"] += 1
            continue
        kept.append(example)
        input_lengths.append(len(input_ids))

    target_ids = tokenize(tokenizer, [example["target_text"] for example in kept])
    return kept, {
        "input_tokens": length_summary(input_lengths),
        "target_tokens": length_summary([len(ids) for ids in target_ids]),
    }


def process_split(name: str, rows: list[Row], mode: str, tokenizer: Any) -> tuple[list[Row], Row]:
    """Build the final examples of a split and its statistics."""
    counts: Counter[str] = Counter()
    examples = build_examples(rows, mode, counts)
    if name in FILTERED_SPLITS:
        examples = drop_duplicates(drop_junk_questions(examples, counts), counts)
    examples, lengths = drop_truncated(examples, tokenizer, counts)
    stats = {
        "source_examples": len(rows),
        "answers_offset_fixed": counts["answers_offset_fixed"],
        "answers_not_found": counts["answers_not_found"],
        "dropped_answer_not_found": counts["dropped_answer_not_found"],
        "dropped_junk_question": counts["dropped_junk_question"],
        "dropped_duplicate": counts["dropped_duplicate"],
        "inputs_over_max_tokens": counts["inputs_over_max_tokens"],
        "dropped_answer_truncated": counts["dropped_answer_truncated"],
        "final_examples": len(examples),
        "titles": len({example["title"] for example in examples}),
    }
    return examples, stats | lengths


def load_splits(val_fraction: float, seed: int) -> dict[str, list[Row]]:
    """Load SQuAD from the local cache and return the train, validation and test rows."""
    from datasets import load_dataset

    squad = load_dataset(SQUAD)
    splits = split_by_title(squad["train"], val_fraction, seed)
    splits["test"] = squad["validation"].to_list()
    return splits


def save(splits: dict[str, list[Row]], stats: Row, out: Path) -> None:
    """Save the splits as a DatasetDict, with stats.json in the same folder."""
    from datasets import Dataset, DatasetDict

    datasets = {
        name: Dataset.from_dict({column: [row[column] for row in rows] for column in COLUMNS})
        for name, rows in splits.items()
    }
    DatasetDict(datasets).save_to_disk(out)
    text = json.dumps(stats, indent=2, ensure_ascii=False) + "\n"
    (out / "stats.json").write_text(text, encoding="utf-8", newline="\n")


def print_summary(stats: Row) -> None:
    """Print the statistics as a table with one column per split."""
    splits = stats["splits"]
    print(f"\n=== mode={stats['mode']} ===")
    print(f"{'':<28}" + "".join(f"{name:>12}" for name in splits))
    for key, value in next(iter(splits.values())).items():
        if isinstance(value, dict):
            for name in value:
                cells = "".join(f"{split[key].get(name, '-'):>12}" for split in splits.values())
                print(f"{key + ' ' + name:<28}{cells}")
        else:
            print(f"{key:<28}" + "".join(f"{split[key]:>12}" for split in splits.values()))


def print_samples(splits: dict[str, list[Row]], seed: int, n_samples: int = 3) -> None:
    """Print a few random examples of each split."""
    rng = random.Random(seed)
    for name, rows in splits.items():
        print(f"\n--- {name}: random examples ---")
        for row in rng.sample(rows, min(n_samples, len(rows))):
            print(f"[{row['id']}] {row['title']}")
            print(f"  input:  {row['input_text']}")
            print(f"  target: {row['target_text']}")
            print(f"  answer: {row['answer_text']}")


def fraction(value: str) -> float:
    """Parse a command-line number strictly between 0 and 1."""
    number = float(value)
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError(f"{value} is not strictly between 0 and 1")
    return number


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("paragraph", "window"), required=True)
    parser.add_argument("--val-fraction", type=fraction, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, help="default: data/processed/<mode>")
    args = parser.parse_args(argv)
    args.out = args.out or Path("data/processed") / args.mode
    return args


def main() -> None:
    """Run the whole preparation."""
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # SQuAD has characters Windows cannot print.

    tokenizer = load_tokenizer()
    splits, split_stats = {}, {}
    for name, rows in load_splits(args.val_fraction, args.seed).items():
        splits[name], split_stats[name] = process_split(name, rows, args.mode, tokenizer)
    assert_no_title_overlap(splits)

    stats = {
        "mode": args.mode,
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "tokenizer": TOKENIZER,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "splits": split_stats,
    }
    save(splits, stats, args.out)
    print_summary(stats)
    print_samples(splits, args.seed)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()

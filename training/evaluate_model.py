"""Evaluate a fine-tuned question-generation model on a split of prepared data.

Generation uses the settings of the model's train_config.toml, so it matches the evaluation done
during training. Writes metrics.json and predictions.jsonl to results/<model>__on__<data>/.

Usage: uv run python training/evaluate_model.py --model outputs/t5-small-window/final
           --data data/processed/paragraph [--common-ids] [--limit N] [--batch-size B]

This file must not be named evaluate.py: a script run from this folder would import it in place
of the `evaluate` library.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest import mock

# Run as a script, only this folder is on the path; training.train needs the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# The Hugging Face libraries read these when imported, so they must be set first.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_EVALUATE_OFFLINE"] = "1"

import evaluate
import nltk
import torch
from datasets import Dataset, load_from_disk
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from mcqgen.qg import generate_questions
from mcqgen.qg_format import HL_TOKEN
from training.compare import INPUT_TYPES, METRIC_NAMES
from training.train import (
    PROJECT_ROOT,
    TrainConfig,
    git_state,
    load_config,
    positive_int,
)

CONFIG_FILE = "train_config.toml"


def common_ids(id_lists: Iterable[Sequence[str]]) -> set[str]:
    """Return the ids present in every list.

    Raises:
        ValueError: if a list holds the same id twice, since ids must identify questions.
    """
    result: set[str] | None = None
    for ids in id_lists:
        unique = set(ids)
        if len(unique) != len(ids):
            raise ValueError("the same question id appears twice in one split")
        result = unique if result is None else result & unique
    if result is None:
        raise ValueError("no id lists were given")
    return result


def rows_to_evaluate(ids: Sequence[str], keep: set[str] | None, limit: int | None) -> list[int]:
    """Return the indices of the rows to evaluate, in dataset order.

    Without ``keep``, the limit takes the first rows. With it, the limit takes the first ids in
    sorted order, so that every input type keeps exactly the same questions.
    """
    if keep is None:
        return list(range(len(ids) if limit is None else min(limit, len(ids))))
    if limit is not None:
        keep = set(sorted(keep)[:limit])
    return [index for index, question_id in enumerate(ids) if question_id in keep]


def model_name(model_path: Path) -> str:
    """Name a model after its run folder: outputs/t5-small-window/final is t5-small-window."""
    if model_path.name == "final":
        return model_path.parent.name
    if model_path.name.startswith("checkpoint-"):
        return f"{model_path.parent.name}-{model_path.name}"
    return model_path.name


def run_name(model_path: Path, data_dir: Path, limit: int | None) -> str:
    """Name the results folder after the model and the data; a --limit run is kept apart."""
    name = f"{model_name(model_path)}__on__{data_dir.name}"
    return name if limit is None else f"{name}__limit{limit}"


def ids_digest(ids: Iterable[str]) -> str:
    """Return a hash of the set of ids, which compare.py uses to check the question sets match."""
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def load_meteor() -> evaluate.EvaluationModule:
    """Load METEOR without letting it go online.

    Its script calls nltk.download() when it loads, which always fetches the NLTK index, even
    when the packages are present. download_assets.py installs them and verify_offline.py checks
    them, so the calls are skipped.
    """
    with mock.patch.object(nltk, "download", return_value=True):
        return evaluate.load("meteor")


class EvaluationMetrics:
    """SacreBLEU, ROUGE-L and METEOR on the whole set, all on a 0-100 scale."""

    def __init__(self) -> None:
        """Load the three metrics from the local caches."""
        evaluate.logging.set_verbosity_error()
        self._rouge = evaluate.load("rouge")
        self._bleu = evaluate.load("sacrebleu")
        self._meteor = load_meteor()

    def compute(
        self, predictions: list[str], references: list[str]
    ) -> tuple[dict[str, float], list[float]]:
        """Return the scores of the set, and the sentence-level ROUGE-L of each example.

        The set's ROUGE-L is the exact mean of the sentence scores; the default aggregator would
        estimate it by bootstrap resampling, which varies slightly from one run to the next.
        """
        rouge = self._rouge.compute(
            predictions=predictions,
            references=references,
            rouge_types=["rougeL"],
            use_aggregator=False,
        )
        sentence_rouge = [100 * float(score) for score in rouge["rougeL"]]
        bleu = self._bleu.compute(
            predictions=predictions, references=[[reference] for reference in references]
        )
        meteor = self._meteor.compute(predictions=predictions, references=references)
        scores = {
            "bleu": float(bleu["score"]),
            "rougeL": sum(sentence_rouge) / len(sentence_rouge),
            "meteor": 100 * float(meteor["meteor"]),
        }
        return scores, sentence_rouge


def select_rows(
    dataset: Dataset, data_dir: Path, split: str, use_common_ids: bool, limit: int | None
) -> Dataset:
    """Apply --common-ids and --limit, and print what is left."""
    keep = None
    if use_common_ids:
        if data_dir.name not in INPUT_TYPES:
            sys.exit(f"ERROR: --common-ids needs a data folder named one of {INPUT_TYPES}.")
        id_lists = {
            name: list(load_from_disk(data_dir.parent / name)[split]["id"]) for name in INPUT_TYPES
        }
        keep = common_ids(id_lists.values())
        sizes = ", ".join(f"{name} {len(ids):,}" for name, ids in id_lists.items())
        print(f"Common ids: {len(keep):,} questions are in every {split} split ({sizes})")
    indices = rows_to_evaluate(list(dataset["id"]), keep, limit)
    return dataset.select(indices)


def generation_settings(config: TrainConfig) -> dict[str, int]:
    """Return the generation settings that generate_questions() takes from the config."""
    return {
        "num_beams": config.num_beams,
        "no_repeat_ngram_size": config.no_repeat_ngram_size,
        "max_new_tokens": config.max_target_length,
        "max_source_length": config.max_source_length,
        "batch_size": config.per_device_batch_size,
    }


def write_results(
    folder: Path, dataset: Dataset, predictions: list[str], sentence_rouge: list[float]
) -> None:
    """Write one line per example, with its sentence-level ROUGE-L."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = zip(
        list(dataset["id"]),
        list(dataset["input_text"]),
        list(dataset["target_text"]),
        predictions,
        sentence_rouge,
        strict=True,
    )
    with (folder / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for question_id, input_text, reference, prediction, rouge in rows:
            record = {
                "id": question_id,
                "input_text": input_text,
                "reference": reference,
                "prediction": prediction,
                "rougeL": round(rouge, 4),
            }
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write a readable JSON file with Unix line endings."""
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def format_duration(seconds: float) -> str:
    """Format a duration as 1h 02m 03s."""
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes // 60}h {minutes % 60:02d}m {seconds:02d}s"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="folder of the saved model")
    parser.add_argument("--data", type=Path, required=True, help="prepared data folder")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--common-ids",
        action="store_true",
        help=f"keep only the questions present in every input type ({', '.join(INPUT_TYPES)})",
    )
    parser.add_argument("--limit", type=positive_int, metavar="N", help="evaluate N questions")
    parser.add_argument(
        "--batch-size", type=positive_int, help="default: the batch size of train_config.toml"
    )
    parser.add_argument("--out", type=Path, default=Path("results"), help="results folder")
    return parser.parse_args(argv)


def main() -> None:
    """Generate the questions, score them and save everything."""
    args = parse_args()
    start_time, start = datetime.now().astimezone(), time.perf_counter()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # SQuAD has characters Windows cannot print.

    config = load_config(args.model / CONFIG_FILE)
    if args.batch_size:
        config = replace(config, per_device_batch_size=args.batch_size)
    dataset = load_from_disk(args.data)[args.split]
    dataset = select_rows(dataset, args.data, args.split, args.common_ids, args.limit)
    folder = args.out / run_name(args.model, args.data, args.limit)

    # Loaded before generating, so that a missing metric fails at once and not after an hour.
    metrics = EvaluationMetrics()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: CUDA is not available, so generation runs on the CPU and will be slow.")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.convert_tokens_to_ids(HL_TOKEN) == tokenizer.unk_token_id:
        sys.exit(f"ERROR: the tokenizer in {args.model} does not know the {HL_TOKEN} marker.")
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device)

    settings = generation_settings(config)
    print(f"\n=== Evaluating {args.model.as_posix()} on {args.data.as_posix()} ({args.split}) ===")
    print(f"{len(dataset):,} questions on {device}")
    print("Generation: " + ", ".join(f"{key} {value}" for key, value in settings.items()))
    predictions = generate_questions(model, tokenizer, list(dataset["input_text"]), config)
    scores, sentence_rouge = metrics.compute(predictions, list(dataset["target_text"]))
    write_results(folder, dataset, predictions, sentence_rouge)

    run_time = time.perf_counter() - start
    commit, dirty = git_state(PROJECT_ROOT)
    write_json(
        folder / "metrics.json",
        {
            "model": model_name(args.model),
            "data": args.data.name,
            "metrics": {key: round(value, 4) for key, value in scores.items()},
            "n_examples": len(dataset),
            "split": args.split,
            "common_ids": args.common_ids,
            "limit": args.limit,
            "question_ids_sha256": ids_digest(list(dataset["id"])),
            "model_path": args.model.as_posix(),
            "data_dir": args.data.as_posix(),
            "generation": settings,
            "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "git_commit": commit,
            "git_uncommitted_changes": dirty,
            "start_time": start_time.isoformat(timespec="seconds"),
            "run_time_seconds": round(run_time, 1),
        },
    )

    summary = " | ".join(f"{METRIC_NAMES[key]} {value:.2f}" for key, value in scores.items())
    print(
        f"{model_name(args.model)} on {args.data.name}: {len(dataset):,} questions | {summary} | "
        f"{format_duration(run_time)} -> {folder.as_posix()}"
    )
    if dirty:
        print(f"WARNING: there are uncommitted changes, so commit {commit[:7]} is not this code.")


if __name__ == "__main__":
    main()

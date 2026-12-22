"""Fine-tune T5 on answer-aware question generation.

The input texts are used as prepared by prepare_data.py: they already hold the task prefix and
the highlight markers.

Usage: uv run python training/train.py --config configs/t5_small_window.toml [--overfit N]
"""

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

# The Hugging Face libraries read these when imported, so they must be set first.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_EVALUATE_OFFLINE"] = "1"

import evaluate
import torch
import transformers
from datasets import Dataset, load_from_disk
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProgressCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from mcqgen.qg_format import HL_TOKEN

OVERFIT_MIN_EPOCHS = 30
OVERFIT_MIN_STEPS = 300  # With few examples, 30 epochs are too few steps to memorise them.
OVERFIT_EVALUATIONS = 10
OVERFIT_LOGGING_STEPS = 5
N_SAMPLES = 5
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Folders the scripts write to, relative to the project root.
OUTPUT_DIRS = ("data", "outputs", "results")


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters of a run; the fields are exactly the keys of the TOML file."""

    model_name: str
    data_dir: str
    output_dir: str
    max_source_length: int
    max_target_length: int
    learning_rate: float
    num_epochs: int
    warmup_ratio: float
    weight_decay: float
    seed: int
    per_device_batch_size: int
    gradient_accumulation_steps: int
    logging_steps: int
    eval_generation_examples: int
    num_beams: int
    no_repeat_ngram_size: int

    @property
    def effective_batch_size(self) -> int:
        """Return the number of examples behind each optimizer step."""
        return self.per_device_batch_size * self.gradient_accumulation_steps

    def total_steps(self, n_examples: int) -> int:
        """Return the number of optimizer steps of the whole run."""
        batches = math.ceil(n_examples / self.per_device_batch_size)
        return math.ceil(batches / self.gradient_accumulation_steps) * self.num_epochs


def load_config(path: Path) -> TrainConfig:
    """Read a TOML file; a missing or unknown key raises a TypeError that names it."""
    with path.open("rb") as file:
        return TrainConfig(**tomllib.load(file))


def overfit_config(config: TrainConfig, n_examples: int) -> TrainConfig:
    """Adapt a config to memorising ``n_examples`` examples, in its own output folder."""
    steps_per_epoch = replace(config, num_epochs=1).total_steps(n_examples)
    return replace(
        config,
        output_dir=f"{config.output_dir}-overfit",
        num_epochs=max(OVERFIT_MIN_EPOCHS, math.ceil(OVERFIT_MIN_STEPS / steps_per_epoch)),
        logging_steps=OVERFIT_LOGGING_STEPS,
    )


def add_highlight_token(tokenizer: PreTrainedTokenizerBase, model: PreTrainedModel) -> None:
    """Add the highlight marker to the tokenizer and fit the model's embeddings to it.

    T5's embedding matrix is padded to 32128 rows, more than the tokenizer uses. Rounding up
    to a multiple of 64 keeps that size instead of shrinking the matrix.
    """
    tokenizer.add_tokens([HL_TOKEN], special_tokens=True)
    model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=64)


def tokenize_dataset(
    dataset: Dataset, tokenizer: PreTrainedTokenizerBase, config: TrainConfig
) -> Dataset:
    """Replace the text columns by truncated token ids, left unpadded for the collator."""

    def tokenize(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        encoded = tokenizer(
            batch["input_text"], max_length=config.max_source_length, truncation=True
        )
        targets = tokenizer(
            text_target=batch["target_text"], max_length=config.max_target_length, truncation=True
        )
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": targets["input_ids"],
        }

    # In memory, so that no cache files are written inside the prepared data folder.
    return dataset.map(
        tokenize,
        batched=True,
        remove_columns=dataset.column_names,
        keep_in_memory=True,
        desc="Tokenizing",
    )


def fixed_subset(dataset: Dataset, size: int, seed: int) -> Dataset:
    """Return a random subset that only depends on the seed and the dataset size."""
    size = min(size, len(dataset))
    return dataset.select(sorted(random.Random(seed).sample(range(len(dataset)), size)))


def generate_questions(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    inputs: Sequence[str],
    config: TrainConfig,
) -> list[str]:
    """Generate one question per input text with beam search."""
    model.eval()
    questions = []
    batch_size = config.per_device_batch_size
    for i in tqdm(range(0, len(inputs), batch_size), desc="Generating", leave=False):
        batch = tokenizer(
            list(inputs[i : i + batch_size]),
            max_length=config.max_source_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                max_new_tokens=config.max_target_length,
                num_beams=config.num_beams,
                no_repeat_ngram_size=config.no_repeat_ngram_size,
            )
        questions += tokenizer.batch_decode(output, skip_special_tokens=True)
    return [question.strip() for question in questions]


class QuestionMetrics:
    """ROUGE-L and SacreBLEU, both on a 0-100 scale."""

    def __init__(self) -> None:
        """Load both metrics from the local cache."""
        evaluate.logging.set_verbosity_error()
        self._rouge = evaluate.load("rouge")
        self._bleu = evaluate.load("sacrebleu")

    def compute(self, predictions: list[str], references: list[str]) -> dict[str, float]:
        """Compare the generated questions with the reference ones."""
        rouge = self._rouge.compute(
            predictions=predictions, references=references, rouge_types=["rougeL"]
        )
        bleu = self._bleu.compute(
            predictions=predictions, references=[[reference] for reference in references]
        )
        return {"rougeL": 100 * float(rouge["rougeL"]), "bleu": float(bleu["score"])}


class ReadableProgress(ProgressCallback):
    """The default progress bar, with one short line per logging step instead of a dict."""

    def on_log(self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any) -> None:
        """Print the training loss and learning rate; evaluation prints its own line."""
        if logs and "loss" in logs:
            tqdm.write(
                f"step {state.global_step:>5}/{state.max_steps} | epoch {state.epoch:5.2f} | "
                f"loss {logs['loss']:.4f} | lr {logs['learning_rate']:.2e}"
            )


class QuestionTrainer(Seq2SeqTrainer):
    """Trainer whose evaluation also generates questions on a fixed subset.

    The loss covers the whole evaluation set, because it selects the best checkpoint. Beam
    search is much slower, so it only runs on the subset.
    """

    def __init__(
        self, *args: Any, config: TrainConfig, generation_set: Dataset, **kwargs: Any
    ) -> None:
        """Store what generation needs; everything else goes to Seq2SeqTrainer."""
        super().__init__(*args, **kwargs)
        self.config = config
        self.generation_set = generation_set
        self.question_metrics = QuestionMetrics()

    def evaluate(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        """Compute the loss, then the generation metrics, and print them on one line."""
        metrics = super().evaluate(*args, **kwargs)
        questions = generate_questions(
            self.model, self.processing_class, self.generation_set["input_text"], self.config
        )
        scores = self.question_metrics.compute(questions, list(self.generation_set["target_text"]))
        scores = {f"eval_{name}": value for name, value in scores.items()}
        self.log(dict(scores))
        tqdm.write(
            f"== evaluation, epoch {self.state.epoch or 0:.0f} | "
            f"val loss {metrics['eval_loss']:.4f} | ROUGE-L {scores['eval_rougeL']:.2f} | "
            f"BLEU {scores['eval_bleu']:.2f}"
        )
        return metrics | scores


def training_arguments(config: TrainConfig, overfit: bool) -> Seq2SeqTrainingArguments:
    """Translate the config into Trainer arguments.

    A real run evaluates and saves at each epoch. The overfit check has many tiny epochs, so
    it evaluates at regular intervals instead, and saves nothing.
    """
    return Seq2SeqTrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.per_device_batch_size,
        per_device_eval_batch_size=config.per_device_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        lr_scheduler_type="linear",
        warmup_steps=config.warmup_ratio,  # Below 1, it is a share of the total steps.
        weight_decay=config.weight_decay,
        seed=config.seed,
        bf16=True,  # Never fp16: T5's activations overflow in it.
        dataloader_num_workers=0,  # Worker processes are slow and fragile on Windows.
        eval_strategy="steps" if overfit else "epoch",
        eval_steps=1 / OVERFIT_EVALUATIONS if overfit else None,  # A share of the total steps.
        save_strategy="no" if overfit else "epoch",
        save_total_limit=2,
        load_best_model_at_end=not overfit,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=config.logging_steps,
        report_to=["tensorboard"],
    )


def build_trainer(
    config: TrainConfig, train_set: Dataset, validation_set: Dataset, overfit: bool
) -> QuestionTrainer:
    """Load the model and tokenizer and assemble the trainer from the text datasets."""
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(config.model_name)
    add_highlight_token(tokenizer, model)
    trainer = QuestionTrainer(
        model=model,
        args=training_arguments(config, overfit),
        # The collator pads the labels with -100, which the loss ignores.
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        train_dataset=tokenize_dataset(train_set, tokenizer, config),
        eval_dataset=tokenize_dataset(validation_set, tokenizer, config),
        processing_class=tokenizer,
        config=config,
        generation_set=fixed_subset(validation_set, config.eval_generation_examples, config.seed),
    )
    trainer.remove_callback(ProgressCallback)
    trainer.add_callback(ReadableProgress())
    return trainer


def git_state(repo: Path) -> tuple[str | None, bool | None]:
    """Return the commit hash and whether the code differs from it, or None if unknown.

    Only tracked files count: untracked files are ignored, and so are the folders the scripts
    write to (OUTPUT_DIRS), since a new result there is not a change of the code.
    """

    def git(*arguments: str) -> str:
        command = ["git", "-C", str(repo), *arguments]
        return subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", check=True
        ).stdout.strip()

    excluded = [f":(exclude){folder}/" for folder in OUTPUT_DIRS]
    try:
        status = git("status", "--porcelain", "--untracked-files=no", "--", *excluded)
        return git("rev-parse", "HEAD"), bool(status)
    except (OSError, subprocess.CalledProcessError):  # No git, no repository or no commit.
        return None, None


def record_run(config: TrainConfig, start_time: datetime, repo: Path = PROJECT_ROOT) -> None:
    """Write run_info.json in the output folder and warn if the code is not committed."""
    commit, dirty = git_state(repo)
    info = {
        "git_commit": commit,
        "git_uncommitted_changes": dirty,
        "start_time": start_time.isoformat(timespec="seconds"),
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "config": asdict(config),
    }
    folder = Path(config.output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(info, indent=2, ensure_ascii=False) + "\n"
    (folder / "run_info.json").write_text(text, encoding="utf-8", newline="\n")

    if commit is None:
        print("\nWARNING: the git commit could not be read, so this run is not traceable.")
    elif dirty:
        print(
            f"\nWARNING: there are uncommitted changes. Commit {commit[:7]} does not match the "
            "code of this run,\n         so it may not be reproducible."
        )


def print_startup(config: TrainConfig, n_train: int, n_validation: int) -> None:
    """Print what is about to run."""
    lines = {
        "GPU": torch.cuda.get_device_name(),
        "Model": config.model_name,
        "Train examples": f"{n_train:,}",
        "Validation examples": f"{n_validation:,}",
        "Optimizer steps": f"{config.total_steps(n_train):,} ({config.num_epochs} epochs)",
        "Effective batch size": f"{config.effective_batch_size} "
        f"({config.per_device_batch_size} x {config.gradient_accumulation_steps} accumulation)",
        "Output folder": config.output_dir,
    }
    print("\n=== Training ===")
    for name, value in lines.items():
        print(f"{name + ':':<22}{value}")
    print(flush=True)


def print_samples(trainer: QuestionTrainer) -> None:
    """Print a few examples with their reference and generated questions."""
    samples = trainer.generation_set.select(range(min(N_SAMPLES, len(trainer.generation_set))))
    inputs = list(samples["input_text"])
    questions = generate_questions(trainer.model, trainer.processing_class, inputs, trainer.config)
    print("\n=== Examples ===")
    for text, reference, question in zip(inputs, samples["target_text"], questions, strict=True):
        print(f"input:     {text}\nreference: {reference}\ngenerated: {question}\n")


def save_final(trainer: QuestionTrainer, config_path: Path) -> Path:
    """Save the model, its tokenizer and the config file together; return their folder."""
    folder = Path(trainer.config.output_dir) / "final"
    trainer.save_model(str(folder))  # Also saves the tokenizer, as the processing class.
    shutil.copyfile(config_path, folder / "train_config.toml")
    return folder


def check_can_start(output_dir: Path) -> None:
    """Exit if there is no GPU, or if an earlier run's checkpoints would be mixed with ours."""
    if not torch.cuda.is_available():
        sys.exit("ERROR: CUDA is not available. Run scripts/check_env.py to find out why.")
    if any(output_dir.glob("checkpoint-*")):
        sys.exit(f"ERROR: {output_dir} already holds checkpoints. Move it or change output_dir.")


def positive_int(value: str) -> int:
    """Parse a command-line integer greater than zero."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"{value} is not a positive number")
    return number


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="TOML file")
    parser.add_argument(
        "--overfit",
        type=positive_int,
        metavar="N",
        help="check that the model can memorise the first N training examples; saves no model",
    )
    return parser.parse_args(argv)


def main() -> None:
    """Run the whole training."""
    args = parse_args()
    start_time, start = datetime.now().astimezone(), time.perf_counter()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # SQuAD has characters Windows cannot print.

    config = load_config(args.config)
    data = load_from_disk(config.data_dir)
    train_set, validation_set = data["train"], data["validation"]
    if args.overfit:
        train_set = train_set.select(range(min(args.overfit, len(train_set))))
        validation_set = train_set
        config = overfit_config(config, len(train_set))
    check_can_start(Path(config.output_dir))
    record_run(config, start_time)

    trainer = build_trainer(config, train_set, validation_set, overfit=bool(args.overfit))
    print_startup(config, len(train_set), len(validation_set))
    trainer.train()

    if not args.overfit:
        print(f"\nFinal model saved to {save_final(trainer, args.config)}")
    print_samples(trainer)
    minutes, seconds = divmod(round(time.perf_counter() - start), 60)
    print(f"Total run time:  {minutes // 60}h {minutes % 60:02d}m {seconds:02d}s")
    print(f"Peak GPU memory: {torch.cuda.max_memory_reserved() / 1024**3:.2f} GB")


if __name__ == "__main__":
    main()

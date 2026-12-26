"""Tests of the training script that need no GPU, network, real data or pretrained model."""

import json
import subprocess
from dataclasses import asdict, fields, replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
import torch
import transformers
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    DataCollatorForSeq2Seq,
    PreTrainedTokenizerFast,
    T5Config,
    T5ForConditionalGeneration,
)

from mcqgen.qg_format import HL_TOKEN
from training.train import (
    TrainConfig,
    add_highlight_token,
    fixed_subset,
    generate_questions,
    load_config,
    overfit_config,
    parse_args,
    record_run,
    tokenize_dataset,
    training_arguments,
)

CONFIG_PATH = Path(__file__).parents[1] / "configs" / "t5_small_window.toml"


@pytest.fixture
def config() -> TrainConfig:
    return load_config(CONFIG_PATH)


@pytest.fixture
def pretend_bf16_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let Seq2SeqTrainingArguments accept bf16=True on a machine without a bf16 GPU.

    Transformers checks the hardware when the arguments are built and refuses bf16 without a
    suitable GPU. These tests check our argument logic, not the hardware, so they replace that
    check; a real training run still needs the GPU.
    """
    monkeypatch.setattr(transformers.training_args, "is_torch_bf16_gpu_available", lambda: True)


@pytest.fixture
def tokenizer() -> PreTrainedTokenizerFast:
    """Return a word-level tokenizer that ends every text with </s>, like T5's."""
    words = ["<pad>", "</s>", "<unk>", "a", "cat", "sat", "who", "?"]
    backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.post_processor = processors.TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", 1)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )


def tiny_model(vocab_size: int) -> T5ForConditionalGeneration:
    return T5ForConditionalGeneration(
        T5Config(
            vocab_size=vocab_size,
            d_model=8,
            d_kv=4,
            d_ff=16,
            num_layers=1,
            num_heads=2,
            decoder_start_token_id=0,
        )
    )


def write_config(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_config_file_has_the_expected_hyperparameters(config: TrainConfig) -> None:
    assert config.model_name == "google-t5/t5-small"
    assert config.learning_rate == 3e-4
    assert config.effective_batch_size == 32


def test_config_rejects_missing_and_unknown_keys(tmp_path: Path) -> None:
    text = CONFIG_PATH.read_text(encoding="utf-8")

    with pytest.raises(TypeError, match="learning_rat"):
        load_config(write_config(tmp_path / "unknown.toml", text + "\nlearning_rat = 1.0\n"))
    with pytest.raises(TypeError, match="seed"):
        load_config(write_config(tmp_path / "missing.toml", text.replace("seed = 42", "")))


@pytest.mark.parametrize(
    ("n_examples", "batch", "accumulation", "expected"),
    [(64, 32, 1, 6), (65, 32, 1, 9), (64, 8, 4, 6), (65, 8, 4, 9), (5, 8, 4, 3)],
)
def test_total_steps(
    config: TrainConfig, n_examples: int, batch: int, accumulation: int, expected: int
) -> None:
    values = {field.name: getattr(config, field.name) for field in fields(config)}
    values |= {"per_device_batch_size": batch, "gradient_accumulation_steps": accumulation}

    assert TrainConfig(**values).total_steps(n_examples) == expected


def test_overfit_mode_never_saves_and_uses_its_own_folder(
    config: TrainConfig, pretend_bf16_gpu: None
) -> None:
    overfit = overfit_config(config, n_examples=64)
    arguments = training_arguments(overfit, overfit=True)

    assert overfit.output_dir != config.output_dir
    assert arguments.save_strategy == "no"
    assert arguments.load_best_model_at_end is False
    assert arguments.logging_steps == 5


@pytest.mark.parametrize(("n_examples", "epochs"), [(10, 300), (64, 150), (3200, 30)])
def test_overfit_epochs_give_enough_steps(
    config: TrainConfig, n_examples: int, epochs: int
) -> None:
    assert overfit_config(config, n_examples).num_epochs == epochs


def test_training_arguments_of_a_real_run(config: TrainConfig, pretend_bf16_gpu: None) -> None:
    arguments = training_arguments(config, overfit=False)

    assert arguments.bf16 and not arguments.fp16
    assert arguments.dataloader_num_workers == 0
    assert arguments.save_total_limit == 2
    assert arguments.load_best_model_at_end and arguments.metric_for_best_model == "eval_loss"
    assert arguments.greater_is_better is False
    assert arguments.get_warmup_steps(1000) == 50


@pytest.mark.parametrize(("vocab_size", "expected"), [(8, 64), (128, 64), (64, 64)])
def test_add_highlight_token(
    tokenizer: PreTrainedTokenizerFast, vocab_size: int, expected: int
) -> None:
    model = tiny_model(vocab_size)

    add_highlight_token(tokenizer, model)

    hl_id = tokenizer.convert_tokens_to_ids(HL_TOKEN)
    assert tokenizer(f"a {HL_TOKEN} cat {HL_TOKEN}")["input_ids"] == [3, hl_id, 4, hl_id, 1]
    assert hl_id < model.get_input_embeddings().num_embeddings == expected


def test_tokenize_and_collate_truncate_and_mask_padding(
    config: TrainConfig, tokenizer: PreTrainedTokenizerFast
) -> None:
    rows = {
        "id": ["1", "2"],
        "input_text": ["a cat sat", "cat " * 600],
        "target_text": ["who ?", "who " * 100],
    }

    tokenized = tokenize_dataset(Dataset.from_dict(rows), tokenizer, config)
    batch = DataCollatorForSeq2Seq(tokenizer, model=tiny_model(64))(list(tokenized))

    assert set(tokenized.column_names) == {"input_ids", "attention_mask", "labels"}
    assert batch["input_ids"].shape == (2, 512)
    assert batch["labels"].shape == (2, 64)
    assert batch["labels"][0].tolist() == [6, 7, 1] + [-100] * 61
    assert -100 not in batch["labels"][1]
    assert batch["attention_mask"][0].sum() == 4


def test_fixed_subset_is_reproducible() -> None:
    dataset = Dataset.from_dict({"id": list(range(100))})

    subset = fixed_subset(dataset, 10, seed=42)["id"][:]

    assert len(set(subset)) == 10
    assert subset == fixed_subset(dataset, 10, seed=42)["id"][:]
    assert subset != fixed_subset(dataset, 10, seed=1)["id"][:]
    assert len(fixed_subset(dataset, 500, seed=42)) == 100


def test_generate_questions_returns_one_text_per_input(
    config: TrainConfig, tokenizer: PreTrainedTokenizerFast
) -> None:
    inputs = ["a cat sat"] * (config.per_device_batch_size + 1)

    questions = generate_questions(tiny_model(len(tokenizer)), tokenizer, inputs, config)

    assert len(questions) == len(inputs)
    assert not any("<pad>" in question or "</s>" in question for question in questions)


@pytest.mark.parametrize("value", ["0", "-3"])
def test_overfit_must_be_positive(value: str) -> None:
    with pytest.raises(SystemExit):
        parse_args(["--config", "x.toml", "--overfit", value])


def git(repo: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    command = ["git", "-C", str(repo), *identity, "-c", "commit.gpgsign=false", *arguments]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Return a git repository with one commit and no other change."""
    folder = tmp_path / "repo"
    folder.mkdir()
    git(folder, "init")
    (folder / "code.py").write_text("x = 1", encoding="utf-8")
    git(folder, "add", ".")
    git(folder, "commit", "-m", "first")
    return folder


def run_info(config: TrainConfig, tmp_path: Path, repo: Path) -> dict:
    """Record a run in a new output folder and return the content of run_info.json."""
    config = replace(config, output_dir=str(tmp_path / "out" / "run"))
    record_run(config, datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC), repo)
    info = json.loads((tmp_path / "out" / "run" / "run_info.json").read_text(encoding="utf-8"))
    assert info["config"] == asdict(config)
    return info


def test_record_run_of_committed_code(
    config: TrainConfig, tmp_path: Path, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    info = run_info(config, tmp_path, repo)

    assert info["git_commit"] == git(repo, "rev-parse", "HEAD")
    assert info["git_uncommitted_changes"] is False
    assert info["start_time"] == "2026-01-02T03:04:05+00:00"
    assert info["transformers_version"] == transformers.__version__
    assert info["torch_version"] == torch.__version__
    assert capsys.readouterr().out == ""


def test_record_run_warns_about_uncommitted_changes(
    config: TrainConfig, tmp_path: Path, repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (repo / "code.py").write_text("x = 2", encoding="utf-8")

    assert run_info(config, tmp_path, repo)["git_uncommitted_changes"] is True
    assert "WARNING: there are uncommitted changes" in capsys.readouterr().out


@pytest.mark.parametrize("folder", ["results", "outputs", "data"])
def test_outputs_and_untracked_files_are_not_code_changes(
    config: TrainConfig,
    tmp_path: Path,
    repo: Path,
    capsys: pytest.CaptureFixture[str],
    folder: str,
) -> None:
    tracked = repo / folder / "run" / "metrics.json"
    tracked.parent.mkdir(parents=True)
    tracked.write_text("{}", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "result")
    tracked.write_text('{"bleu": 1}', encoding="utf-8")  # A tracked result changes.
    (repo / folder / "predictions.jsonl").write_text("{}", encoding="utf-8")
    (repo / "new.py").write_text("x = 2", encoding="utf-8")  # Untracked code is ignored.

    assert run_info(config, tmp_path, repo)["git_uncommitted_changes"] is False
    assert capsys.readouterr().out == ""


def test_deleted_tracked_file_counts(config: TrainConfig, tmp_path: Path, repo: Path) -> None:
    (repo / "code.py").unlink()

    assert run_info(config, tmp_path, repo)["git_uncommitted_changes"] is True


def test_record_run_without_git_does_not_block(
    config: TrainConfig, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run_info(config, tmp_path, tmp_path / "missing")["git_commit"] is None
    assert "WARNING: the git commit could not be read" in capsys.readouterr().out

"""Download every model, dataset and metric the project needs into the default user caches.

Safe to run again: assets that are already complete are skipped without using the network.
The spaCy model is not handled here, because uv installs it as a regular dependency.

Usage: uv run python scripts/download_assets.py
"""

import os
import sys
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

import evaluate
import nltk
from datasets import config as datasets_config
from datasets import load_dataset
from evaluate import config as evaluate_config
from huggingface_hub import constants as hub_constants
from huggingface_hub import snapshot_download, try_to_load_from_cache
from nltk.downloader import Downloader

MAX_ATTEMPTS = 5

# Only the files PyTorch needs: the repos also hold TensorFlow, Flax, ONNX and Rust weights.
HF_MODELS = {
    "google-t5/t5-small": [
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "spiece.model",
        "tokenizer.json",
        "tokenizer_config.json",
    ],
    "google-t5/t5-base": [
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "spiece.model",
        "tokenizer.json",
    ],
    "sentence-transformers/all-MiniLM-L6-v2": [
        "1_Pooling/config.json",
        "config.json",
        "config_sentence_transformers.json",
        "model.safetensors",
        "modules.json",
        "sentence_bert_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
    ],
    # Extractive QA trained on SQuAD 2.0 (it can answer "no answer"): the question filter.
    "deepset/roberta-base-squad2": [
        "config.json",
        "merges.txt",
        "model.safetensors",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "vocab.json",
    ],
}
SQUAD = "rajpurkar/squad"
SQUAD_SPLITS = ("train", "validation")
# Package name and the folder NLTK keeps it in. METEOR needs all three.
NLTK_PACKAGES = {"wordnet": "corpora", "omw-1.4": "corpora", "punkt_tab": "tokenizers"}
# `evaluate` installs no metric code: it downloads one script per metric.
METRICS = ("rouge", "sacrebleu", "meteor")


def disk_size(path: Path) -> int:
    """Return the size in bytes of a file or folder, without counting symlink targets."""
    if path.is_file():
        return path.stat().st_size
    return sum(
        os.lstat(os.path.join(root, name)).st_size
        for root, _, names in os.walk(path)
        for name in names
    )


def fetch(name: str, is_present: Callable[[], bool], download: Callable[[], object]) -> None:
    """Download an asset unless it is present, retrying failures, and exit if it never works."""
    if is_present():
        print(f"[skip]     {name}: already present", flush=True)
        return
    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"[download] {name} (attempt {attempt}/{MAX_ATTEMPTS})", flush=True)
        try:
            download()
            if not is_present():
                raise RuntimeError("the download finished but files are missing from the cache")
            return
        except Exception as exc:  # Each library raises its own network errors.
            print(f"           failed: {type(exc).__name__}: {exc}", flush=True)
            if attempt == MAX_ATTEMPTS:
                sys.exit(f"\nERROR: could not download '{name}' after {MAX_ATTEMPTS} attempts.")
            time.sleep(2**attempt)


def hub_folder(repo_id: str, repo_type: str) -> Path:
    return Path(hub_constants.HF_HUB_CACHE) / f"{repo_type}s--{repo_id.replace('/', '--')}"


def fetch_model(repo_id: str, files: list[str]) -> list[Path]:
    fetch(
        repo_id,
        lambda: all(isinstance(try_to_load_from_cache(repo_id, file), str) for file in files),
        lambda: snapshot_download(repo_id, allow_patterns=files),
    )
    return [hub_folder(repo_id, "model")]


def fetch_squad() -> list[Path]:
    # `datasets` keeps the raw Parquet files in the Hub cache and the Arrow files in its own.
    arrow_folder = Path(datasets_config.HF_DATASETS_CACHE) / SQUAD.replace("/", "___")

    def is_present() -> bool:
        return any(
            all((info.parent / f"squad-{split}.arrow").is_file() for split in SQUAD_SPLITS)
            for info in arrow_folder.glob("plain_text/*/*/dataset_info.json")
            if not info.parent.name.endswith(".incomplete")
        )

    fetch(SQUAD, is_present, lambda: load_dataset(SQUAD))
    return [arrow_folder, hub_folder(SQUAD, "dataset")]


def fetch_nltk(package: str, category: str) -> list[Path]:
    folder = Path(Downloader().default_download_dir())
    archive = folder / category / f"{package}.zip"
    # A truncated zip has no central directory, so is_zipfile() rejects partial downloads.
    fetch(
        f"nltk:{package}",
        lambda: zipfile.is_zipfile(archive),
        lambda: nltk.download(package, download_dir=str(folder), quiet=True, raise_on_error=True),
    )
    # Some packages are also extracted next to their archive.
    return [path for path in (archive, archive.with_suffix("")) if path.exists()]


def fetch_metric(metric: str) -> list[Path]:
    # The script is stored in a subfolder named after its hash.
    folder = (
        Path(evaluate_config.HF_MODULES_CACHE)
        / "evaluate_modules"
        / "metrics"
        / f"evaluate-metric--{metric}"
    )
    fetch(
        f"evaluate:{metric}",
        lambda: any(folder.glob(f"*/{metric}.py")),
        lambda: evaluate.load(metric),
    )
    return [folder]


def main() -> None:
    locations = {repo_id: fetch_model(repo_id, files) for repo_id, files in HF_MODELS.items()}
    locations[SQUAD] = fetch_squad()
    for package, category in NLTK_PACKAGES.items():
        locations[f"nltk:{package}"] = fetch_nltk(package, category)
    for metric in METRICS:
        locations[f"evaluate:{metric}"] = fetch_metric(metric)

    print("\nCache locations:")
    total = 0
    for name, paths in locations.items():
        print(f"  {name}")
        for path in paths:
            size = disk_size(path)
            total += size
            print(f"    {size / 1024**2:8.1f} MB  {path}")
    print(f"\nTotal disk size: {total / 1024**2:.1f} MB ({total / 1024**3:.2f} GB)")


if __name__ == "__main__":
    main()

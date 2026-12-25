"""Load every model, dataset and metric with Hugging Face in offline mode and try each one once.

Usage: uv run python scripts/verify_offline.py
"""

import os
import sys
from unittest import mock

# The Hugging Face libraries read these when imported, so they are set first, and the
# libraries are only imported inside the checks below.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_EVALUATE_OFFLINE"] = "1"

SENTENCE = "Marie Curie won the Nobel Prize in Physics in 1903 in Stockholm."


def check_t5(repo_id: str) -> str:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(repo_id)
    inputs = tokenizer("translate English to German: The house is small.", return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=20, do_sample=False)
    translation = tokenizer.decode(output[0], skip_special_tokens=True)
    if not translation.strip():
        raise RuntimeError("the model generated no text")
    return f"{inputs['input_ids'].shape[1]} input tokens, generated: {translation!r}"


def check_sentence_transformer(repo_id: str) -> str:
    from sentence_transformers import SentenceTransformer

    embedding = SentenceTransformer(repo_id).encode(SENTENCE)
    if embedding.shape != (384,):
        raise RuntimeError(f"expected a 384-dimension embedding, got shape {embedding.shape}")
    return f"embedding shape: {embedding.shape}"


def check_qa(repo_id: str) -> str:
    from mcqgen.filtering import QAModel

    qa = QAModel(repo_id)
    [found, missing] = qa.answer(
        [
            ("Who won the Nobel Prize in Physics in 1903?", SENTENCE),
            ("What is the capital of Peru?", SENTENCE),
        ]
    )
    if found.answer is None or "Curie" not in found.answer:
        raise RuntimeError(f"expected an answer naming Curie, got {found.answer!r}")
    return (
        f"on {qa.device}: {found.answer!r} (score {found.score:.2f}); "
        f"unanswerable question -> {missing.answer!r} (score {missing.score:.2f})"
    )


def check_squad(repo_id: str) -> str:
    from datasets import load_dataset

    sizes = {split: len(rows) for split, rows in load_dataset(repo_id).items()}
    if sizes != {"train": 87599, "validation": 10570}:
        raise RuntimeError(f"unexpected SQuAD v1.1 split sizes: {sizes}")
    return f"split sizes: {sizes}"


def check_spacy(model_name: str) -> str:
    import spacy

    entities = [(ent.text, ent.label_) for ent in spacy.load(model_name)(SENTENCE).ents]
    if not entities:
        raise RuntimeError("no entities found in the test sentence")
    return f"entities: {entities}"


def check_wordnet(_: str) -> str:
    from nltk.corpus import wordnet

    synset = wordnet.synsets("dog")[0]
    return f"{synset.name()}: {synset.definition()}"


def check_omw(_: str) -> str:
    from nltk.corpus import wordnet

    synsets = wordnet.synsets("chien", lang="fra")
    if not synsets:
        raise RuntimeError("no French synsets found for 'chien'")
    return f"French 'chien': {synsets[0].name()}"


def check_punkt_tab(_: str) -> str:
    from nltk import word_tokenize

    return f"tokens: {word_tokenize(SENTENCE)[:6]}"


# Score of two identical texts, and the tolerance: METEOR's fragmentation penalty is never 0.
PERFECT_SCORES = {
    "rouge": ("rougeL", 1.0, 1e-6),
    "sacrebleu": ("score", 100.0, 1e-6),
    "meteor": ("meteor", 1.0, 1e-3),
}


def check_metric(name: str) -> str:
    import evaluate
    import nltk

    metric = name.removeprefix("evaluate:")
    # METEOR's script calls nltk.download() when it loads, which always goes online; the NLTK
    # packages it needs are checked on their own above.
    with mock.patch.object(nltk, "download", return_value=True):
        module = evaluate.load(metric)
    scores = module.compute(predictions=[SENTENCE], references=[[SENTENCE]])
    key, perfect, tolerance = PERFECT_SCORES[metric]
    if abs(scores[key] - perfect) > tolerance:
        raise RuntimeError(f"expected {key}={perfect} for identical texts, got {scores[key]}")
    return f"{key} of identical texts: {scores[key]:.4f}"


CHECKS = [
    ("google-t5/t5-small", check_t5),
    ("google-t5/t5-base", check_t5),
    ("sentence-transformers/all-MiniLM-L6-v2", check_sentence_transformer),
    ("deepset/roberta-base-squad2", check_qa),
    ("rajpurkar/squad", check_squad),
    ("en_core_web_lg", check_spacy),
    ("nltk:wordnet", check_wordnet),
    ("nltk:omw-1.4", check_omw),
    ("nltk:punkt_tab", check_punkt_tab),
    ("evaluate:rouge", check_metric),
    ("evaluate:sacrebleu", check_metric),
    ("evaluate:meteor", check_metric),
]


def main() -> None:
    errors = []
    for name, check in CHECKS:
        try:
            print(f"[ok]     {name}\n         {check(name)}", flush=True)
        except Exception as exc:  # A missing asset raises a different error in each library.
            print(f"[FAILED] {name}", flush=True)
            errors.append(f"{name}: {type(exc).__name__}: {str(exc).strip()}")

    if errors:
        sys.exit(
            "\nERROR: some assets are missing or broken:\n"
            + "\n".join(f"  - {error}" for error in errors)
            + "\n\nWhile online, run 'uv sync' and then "
            "'uv run python scripts/download_assets.py'."
        )
    print(f"\nAll {len(CHECKS)} assets load and work offline.")


if __name__ == "__main__":
    main()

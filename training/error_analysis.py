"""Flag common errors in a run's generated questions and pick examples to inspect by hand.

Reads <results dir>/predictions.jsonl (written by evaluate_model.py), prints how often each
signal fires and how ROUGE-L differs with and without it, and writes error_analysis.md with the
lowest-scoring and some random examples, each with an empty "Category:" line to fill in.

Usage: uv run python training/error_analysis.py results/<model>__on__<data> [--examples 30]
           [--seed 42]
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from mcqgen.qg_format import HL_TOKEN, TASK_PREFIX

# Question words, checked in this order where they overlap ("how many" before "how").
WH_WORDS = ("how many", "how much", "what", "who", "when", "where", "why", "how", "which")
# sklearn's list misses a few auxiliaries common in questions.
STOP_WORDS = ENGLISH_STOP_WORDS | {"did", "does", "doing", "s"}
SHORT_RATIO = 0.5  # A prediction under half the reference's length counts as too short.
LONG_RATIO = 1.5
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def words(text: str) -> list[str]:
    """Return the lower-case words of a text, without punctuation."""
    return WORD.findall(text.lower())


def extract_answer(input_text: str) -> str:
    """Return the text between the two highlight markers.

    Raises:
        ValueError: if the input does not hold exactly two markers.
    """
    parts = input_text.split(HL_TOKEN)
    if len(parts) != 3:
        raise ValueError(f"expected 2 {HL_TOKEN} markers, found {len(parts) - 1}")
    return parts[1].strip()


def window_text(input_text: str) -> str:
    """Return the input without its task prefix, markers included."""
    return input_text.removeprefix(TASK_PREFIX)


def wh_word(question: str) -> str | None:
    """Return the first question word of a question, or None if it has none."""
    tokens = words(question)
    for index, token in enumerate(tokens):
        pair = " ".join(tokens[index : index + 2])
        for wh in WH_WORDS:
            if wh in (pair, token):
                return wh
    return None


def contains_words(text: str, phrase: str) -> bool:
    """Say whether the words of ``phrase`` appear consecutively in ``text``, ignoring case.

    Whole words only, so that the answer "a" is not found inside "what".
    """
    needle, haystack = words(phrase), words(text)
    if not needle:
        return False
    return any(
        haystack[i : i + len(needle)] == needle for i in range(len(haystack) - len(needle) + 1)
    )


def repeated_content_words(question: str) -> list[str]:
    """Return the content words that appear twice or more, in alphabetical order."""
    counts = Counter(
        token
        for token in words(question)
        if token.isalpha() and len(token) > 1 and token not in STOP_WORDS
    )
    return sorted(token for token, count in counts.items() if count > 1)


@dataclass(frozen=True)
class Signals:
    """The automatic signals of one prediction."""

    answer_leak: bool
    wh_mismatch: bool
    no_question_mark: bool
    repeated_word: bool
    length_ratio: float
    reference_wh: str | None
    prediction_wh: str | None
    repeated: tuple[str, ...]

    def fired(self) -> list[str]:
        """Describe the signals that fired, with their details."""
        notes = []
        if self.answer_leak:
            notes.append("answer_leak")
        if self.wh_mismatch:
            notes.append(f"wh_mismatch ({self.reference_wh} -> {self.prediction_wh})")
        if self.no_question_mark:
            notes.append("no_question_mark")
        if self.repeated_word:
            notes.append(f"repeated_word ({', '.join(self.repeated)})")
        if self.length_ratio < SHORT_RATIO:
            notes.append(f"short (length ratio {self.length_ratio:.2f})")
        elif self.length_ratio > LONG_RATIO:
            notes.append(f"long (length ratio {self.length_ratio:.2f})")
        return notes


def compute_signals(answer: str, reference: str, prediction: str) -> Signals:
    """Compute every signal of one prediction."""
    reference_wh, prediction_wh = wh_word(reference), wh_word(prediction)
    repeated = repeated_content_words(prediction)
    return Signals(
        answer_leak=contains_words(prediction, answer),
        wh_mismatch=reference_wh != prediction_wh,
        no_question_mark=not prediction.rstrip().endswith("?"),
        repeated_word=bool(repeated),
        length_ratio=len(words(prediction)) / max(1, len(words(reference))),
        reference_wh=reference_wh,
        prediction_wh=prediction_wh,
        repeated=tuple(repeated),
    )


@dataclass(frozen=True)
class Example:
    """One prediction with its answer and signals."""

    id: str
    answer: str
    window: str
    reference: str
    prediction: str
    rouge: float
    signals: Signals


def load_examples(folder: Path) -> list[Example]:
    """Read a run's predictions.jsonl and compute the signals of every row."""
    examples = []
    with (folder / "predictions.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row: dict[str, Any] = json.loads(line)
            try:
                answer = extract_answer(row["input_text"])
            except ValueError as error:
                raise ValueError(f"question {row['id']}: {error}") from error
            examples.append(
                Example(
                    id=row["id"],
                    answer=answer,
                    window=window_text(row["input_text"]),
                    reference=row["reference"],
                    prediction=row["prediction"],
                    rouge=float(row["rougeL"]),
                    signals=compute_signals(answer, row["reference"], row["prediction"]),
                )
            )
    return examples


# Each summary row: its name and the test of an example.
SUMMARY_SIGNALS: dict[str, Callable[[Signals], bool]] = {
    "answer_leak": lambda s: s.answer_leak,
    "wh_mismatch": lambda s: s.wh_mismatch,
    "no_question_mark": lambda s: s.no_question_mark,
    "repeated_word": lambda s: s.repeated_word,
    f"short (length ratio < {SHORT_RATIO})": lambda s: s.length_ratio < SHORT_RATIO,
    f"long (length ratio > {LONG_RATIO})": lambda s: s.length_ratio > LONG_RATIO,
}


def mean(values: Sequence[float]) -> str:
    """Format a mean, or a dash for no values."""
    return f"{sum(values) / len(values):.2f}" if values else "-"


def summary_table(examples: Sequence[Example]) -> str:
    """Return the markdown table of how often each signal fires and its mean ROUGE-L."""
    lines = [
        "| Signal | Predictions | Share | Mean ROUGE-L with | Mean ROUGE-L without |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, test in SUMMARY_SIGNALS.items():
        with_signal = [e.rouge for e in examples if test(e.signals)]
        without = [e.rouge for e in examples if not test(e.signals)]
        share = len(with_signal) / len(examples) if examples else 0.0
        lines.append(
            f"| {name} | {len(with_signal):,} | {share:.1%} | {mean(with_signal)} | "
            f"{mean(without)} |"
        )
    ratios = sorted(e.signals.length_ratio for e in examples)
    if ratios:
        lines += [
            "",
            f"All {len(examples):,} predictions: mean ROUGE-L {mean([e.rouge for e in examples])}"
            f", length ratio mean {sum(ratios) / len(ratios):.2f}, "
            f"median {ratios[len(ratios) // 2]:.2f}.",
        ]
    return "\n".join(lines)


def escape(text: str) -> str:
    """Escape the characters markdown would interpret, such as the <hl> markers."""
    return re.sub(r"([\\`*_<>\[\]|#])", r"\\\1", text)


def example_markdown(number: int, example: Example) -> str:
    """Describe one example, with an empty category line to fill in by hand."""
    signals = ", ".join(example.signals.fired()) or "none"
    return "\n".join(
        [
            f"### {number}. {escape(example.id)} (ROUGE-L {example.rouge:.2f})",
            "",
            f"- **Answer:** {escape(example.answer)}",
            f"- **Window:** {escape(example.window)}",
            f"- **Reference:** {escape(example.reference)}",
            f"- **Prediction:** {escape(example.prediction)}",
            f"- **Signals:** {escape(signals)}",
            "- **Category:** ",
            "",
        ]
    )


def lowest(examples: Sequence[Example], n: int) -> list[Example]:
    """Return the n lowest-scoring examples; ties are broken by id, for a stable order."""
    return sorted(examples, key=lambda e: (e.rouge, e.id))[:n]


def random_sample(examples: Sequence[Example], n: int, seed: int) -> list[Example]:
    """Return n examples drawn without replacement with a fixed seed."""
    return random.Random(seed).sample(list(examples), min(n, len(examples)))


def report_markdown(name: str, examples: Sequence[Example], n: int, seed: int) -> str:
    """Build error_analysis.md: the summary, then the lowest-scoring and random examples."""
    sections = [f"# Error analysis: {name}", "", summary_table(examples), ""]
    sections += [f"## The {n} lowest ROUGE-L examples", ""]
    sections += [example_markdown(i, e) for i, e in enumerate(lowest(examples, n), start=1)]
    sections += [f"## {n} random examples (seed {seed})", ""]
    sample = random_sample(examples, n, seed)
    sections += [example_markdown(i, e) for i, e in enumerate(sample, start=1)]
    return "\n".join(sections)


def main(argv: Sequence[str] | None = None) -> None:
    """Print the summary and write error_analysis.md in the results folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", type=Path, help="folder holding predictions.jsonl")
    parser.add_argument("--examples", type=int, default=30, help="examples per section")
    parser.add_argument("--seed", type=int, default=42, help="seed of the random examples")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

    try:
        examples = load_examples(args.results_dir)
    except (OSError, ValueError) as error:
        sys.exit(f"ERROR: {error}")
    name = args.results_dir.name
    print(f"{name}: {len(examples):,} predictions\n\n{summary_table(examples)}")

    output = args.results_dir / "error_analysis.md"
    text = report_markdown(name, examples, args.examples, args.seed)
    output.write_text(text, encoding="utf-8", newline="\n")
    print(f"\nSaved to {output.as_posix()}")


if __name__ == "__main__":
    main()

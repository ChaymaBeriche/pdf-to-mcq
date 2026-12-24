"""Tests of the error analysis on synthetic predictions."""

import json
from pathlib import Path

import pytest

from mcqgen.qg_format import highlight_answer
from training import error_analysis as ea

CONTEXT = "Marie Curie won the Nobel Prize in Physics in 1903 in Stockholm."
INPUT = highlight_answer(CONTEXT, "1903", CONTEXT.index("1903"))


def test_extract_answer_and_window() -> None:
    assert ea.extract_answer(INPUT) == "1903"
    assert ea.window_text(INPUT) == (
        "Marie Curie won the Nobel Prize in Physics in <hl> 1903 <hl> in Stockholm."
    )
    multi_word = highlight_answer(CONTEXT, "Marie Curie", 0)
    assert ea.extract_answer(multi_word) == "Marie Curie"


@pytest.mark.parametrize("text", ["generate question: no marker", "a <hl> b <hl> c <hl> d"])
def test_extract_answer_needs_two_markers(text: str) -> None:
    with pytest.raises(ValueError, match="expected 2 <hl> markers"):
        ea.extract_answer(text)


@pytest.mark.parametrize(
    ("prediction", "leak"),
    [
        ("When did Marie Curie win the Nobel Prize in 1903?", True),
        ("when did she win it in 1903 ?", True),
        ("When did Marie Curie win the Nobel Prize?", False),
        ("When did Curie win in 19031?", False),  # Whole words only.
    ],
)
def test_answer_leak(prediction: str, leak: bool) -> None:
    assert ea.compute_signals("1903", "When did she win?", prediction).answer_leak is leak


def test_answer_leak_of_a_multi_word_answer_is_case_insensitive() -> None:
    signals = ea.compute_signals("Marie Curie", "Who won?", "Did MARIE CURIE win?")
    assert signals.answer_leak
    assert not ea.compute_signals("Marie Curie", "Who won?", "Did Curie, Marie win?").answer_leak
    assert not ea.compute_signals("a", "Who won?", "What was won?").answer_leak


@pytest.mark.parametrize(
    ("question", "wh"),
    [
        ("What did Curie win?", "what"),
        ("In which year did Curie win?", "which"),
        ("How many prizes did Curie win?", "how many"),
        ("how much money did she get?", "how much"),
        ("How did Curie win?", "how"),
        ("Who won, and when?", "who"),
        ("Curie won the prize in?", None),
    ],
)
def test_wh_word(question: str, wh: str | None) -> None:
    assert ea.wh_word(question) == wh


def test_wh_mismatch() -> None:
    assert not ea.compute_signals("x", "When did she win?", "when was it won?").wh_mismatch
    signals = ea.compute_signals("x", "How many prizes?", "How did she win?")
    assert signals.wh_mismatch
    assert "wh_mismatch (how many -> how)" in signals.fired()
    assert ea.compute_signals("x", "Who won?", "Curie won?").wh_mismatch


@pytest.mark.parametrize(
    ("prediction", "missing"),
    [("Who won?", False), ("Who won ?  ", False), ("Who won", True), ("Who? won.", True)],
)
def test_no_question_mark(prediction: str, missing: bool) -> None:
    assert ea.compute_signals("x", "Who won?", prediction).no_question_mark is missing


@pytest.mark.parametrize(
    ("prediction", "repeated"),
    [
        ("What prize did the prize winner win?", ("prize",)),
        ("What did Curie win in Physics, physics?", ("physics",)),
        ("What is the name of the city of the river?", ()),  # Stop words do not count.
        ("What did she do in 1903 and 1903?", ()),  # Neither do numbers.
    ],
)
def test_repeated_word(prediction: str, repeated: tuple[str, ...]) -> None:
    signals = ea.compute_signals("x", "Who won?", prediction)
    assert signals.repeated == repeated
    assert signals.repeated_word is bool(repeated)


def test_length_ratio() -> None:
    assert ea.compute_signals("x", "Who won the prize?", "Who won?").length_ratio == 0.5
    assert ea.compute_signals("x", "Who won?", "Who won the prize?").length_ratio == 2.0
    assert "short (length ratio 0.25)" in ea.compute_signals("x", "a b c d ?", "a?").fired()
    assert ea.compute_signals("x", "?", "Who won?").length_ratio == 2.0  # No division by 0.


def write_predictions(folder: Path, rows: list[tuple[str, str, float]]) -> Path:
    """Write predictions.jsonl rows of (reference, prediction, ROUGE-L) on the same input."""
    folder.mkdir()
    with (folder / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for i, (reference, prediction, rouge) in enumerate(rows):
            row = {
                "id": f"q{i:02d}",
                "input_text": INPUT,
                "reference": reference,
                "prediction": prediction,
                "rougeL": rouge,
            }
            file.write(json.dumps(row) + "\n")
    return folder


def test_summary_and_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [("When did Curie win the prize?", "When did Curie win the prize?", 100.0)] * 3
    rows.append(("When did Curie win the prize?", "Who won in 1903", 10.0))
    folder = write_predictions(tmp_path / "run", rows)

    ea.main([str(folder), "--examples", "2"])

    output = capsys.readouterr().out
    assert "| answer_leak | 1 | 25.0% | 10.00 | 100.00 |" in output
    assert "| repeated_word | 0 | 0.0% | - | 77.50 |" in output
    report = (folder / "error_analysis.md").read_text(encoding="utf-8")
    assert "## The 2 lowest ROUGE-L examples" in report
    assert "### 1. q03 (ROUGE-L 10.00)" in report
    assert "- **Window:** Marie Curie won the Nobel Prize in Physics in \\<hl\\> 1903" in report
    assert "answer\\_leak, wh\\_mismatch (when -\\> who), no\\_question\\_mark" in report
    assert report.count("- **Category:** \n") == 4
    assert "## 2 random examples (seed 42)" in report


def test_random_examples_are_reproducible(tmp_path: Path) -> None:
    folder = write_predictions(tmp_path / "run", [("Who?", "Who?", float(i)) for i in range(50)])
    examples = ea.load_examples(folder)

    first = [e.id for e in ea.random_sample(examples, 30, seed=42)]
    assert first == [e.id for e in ea.random_sample(examples, 30, seed=42)]
    assert len(set(first)) == 30
    assert [e.id for e in ea.lowest(examples, 3)] == ["q00", "q01", "q02"]

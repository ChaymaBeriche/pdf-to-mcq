"""Tests of the comparison tables, built from fake metrics.json files."""

import json
from pathlib import Path

import pytest

from training import compare

SAME_IDS = "a" * 64


def write_run(
    results: Path,
    model: str,
    data: str,
    bleu: float,
    limit: int | None = None,
    ids_sha: str = SAME_IDS,
    n_examples: int = 10558,
) -> None:
    folder = results / f"{model}__on__{data}" if limit is None else results / f"{model}-{limit}"
    folder.mkdir(parents=True)
    run = {
        "model": model,
        "data": data,
        "metrics": {"bleu": bleu, "rougeL": bleu + 20, "meteor": bleu + 10},
        "n_examples": n_examples,
        "common_ids": True,
        "limit": limit,
        "question_ids_sha256": ids_sha,
    }
    (folder / "metrics.json").write_text(json.dumps(run), encoding="utf-8")


@pytest.fixture
def results(tmp_path: Path) -> Path:
    """Return a results folder with the 2 x 2 runs, written in a scrambled order."""
    write_run(tmp_path, "t5-small-paragraph", "window", 18.5)
    write_run(tmp_path, "t5-small-window", "paragraph", 17.25)
    write_run(tmp_path, "t5-small-window", "window", 21.0)
    write_run(tmp_path, "t5-small-paragraph", "paragraph", 20.25)
    return tmp_path


def test_tables_have_models_as_rows_and_input_types_as_columns(results: Path) -> None:
    runs, skipped = compare.load_runs(results)
    text = compare.comparison_markdown(runs)

    assert skipped == []
    assert "All cells are scored on the same 10,558 questions (--common-ids)." in text
    bleu = text.split("## SacreBLEU\n\n")[1].split("\n\n")[0].splitlines()
    assert bleu == [
        "| Model | window | paragraph |",
        "|---|---:|---:|",
        "| t5-small-paragraph | 18.50 | 20.25 |",
        "| t5-small-window | 21.00 | 17.25 |",
    ]
    assert "## ROUGE-L\n" in text and "| t5-small-window | 41.00 | 37.25 |" in text
    assert "## METEOR\n" in text and "| t5-small-window | 31.00 | 27.25 |" in text


def test_missing_cell_shows_a_dash_and_different_questions_warn(tmp_path: Path) -> None:
    write_run(tmp_path, "t5-small-window", "window", 21.0, ids_sha="b" * 64, n_examples=10570)
    write_run(tmp_path, "t5-small-paragraph", "paragraph", 20.0)

    text = compare.comparison_markdown(compare.load_runs(tmp_path)[0])

    assert "not scored on the same questions" in text
    assert "t5-small-window on window: 10,570" in text
    assert "| t5-small-paragraph | - | 20.00 |" in text


def test_limit_runs_are_skipped(results: Path) -> None:
    write_run(results, "t5-small-window", "window", 99.0, limit=100)

    runs, skipped = compare.load_runs(results)

    assert len(runs) == 4
    assert skipped == ["t5-small-window-100"]


def test_two_runs_of_the_same_cell_are_rejected(results: Path) -> None:
    (results / "copy").mkdir()
    original = results / "t5-small-window__on__window" / "metrics.json"
    (results / "copy" / "metrics.json").write_bytes(original.read_bytes())

    with pytest.raises(ValueError, match="both score t5-small-window on window"):
        compare.load_runs(results)


def test_main_saves_comparison_md(results: Path, capsys: pytest.CaptureFixture[str]) -> None:
    compare.main(["--results", str(results)])

    saved = (results / "comparison.md").read_text(encoding="utf-8")
    assert "| t5-small-window | 21.00 | 17.25 |" in saved
    assert saved in capsys.readouterr().out


def test_empty_results_folder(tmp_path: Path) -> None:
    assert compare.comparison_markdown(compare.load_runs(tmp_path)[0]).startswith("No evaluation")

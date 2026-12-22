"""Tests of the paired bootstrap test on small synthetic predictions."""

import json
import random
from pathlib import Path

import pytest
import sacrebleu

from training import significance

IDS = [f"q{i:02d}" for i in range(60)]
WORDS = ["what", "who", "when", "where", "which", "year", "city"]
WORDS += ["river", "name", "king", "war", "team", "film", "song"]


def questions(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return [" ".join(rng.choices(WORDS, k=8)) + " ?" for _ in range(n)]


def write_run(folder: Path, ids: list[str], references: list[str], predictions: list[str]) -> Path:
    """Write a predictions.jsonl whose sentence ROUGE-L is the share of exact predictions."""
    folder.mkdir(parents=True)
    with (folder / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for question_id, reference, prediction in zip(ids, references, predictions, strict=True):
            row = {
                "id": question_id,
                "input_text": "generate question: ...",
                "reference": reference,
                "prediction": prediction,
                "rougeL": 100.0 if prediction == reference else 20.0,
            }
            file.write(json.dumps(row) + "\n")
    return folder


@pytest.fixture
def references() -> list[str]:
    return questions(60, seed=1)


def test_identical_systems_have_a_difference_of_zero(tmp_path: Path, references: list[str]) -> None:
    predictions = questions(60, seed=2)
    a = significance.load_predictions(write_run(tmp_path / "a", IDS, references, predictions))
    b = significance.load_predictions(write_run(tmp_path / "b", IDS, references, predictions))

    summaries = significance.paired_bootstrap(a, b, samples=500, seed=0)

    for summary in summaries.values():
        assert summary["difference"] == 0
        assert summary["ci95"] == [0, 0]
        assert summary["a_better_fraction"] == summary["b_better_fraction"] == 0
        assert summary["tie_fraction"] == 1


def test_a_clearly_better_system_wins_every_sample(tmp_path: Path, references: list[str]) -> None:
    worse = questions(60, seed=3)
    better = [ref if i % 4 else worse[i] for i, ref in enumerate(references)]  # 75 % exact.
    a = significance.load_predictions(write_run(tmp_path / "a", IDS, references, better))
    b = significance.load_predictions(write_run(tmp_path / "b", IDS, references, worse))

    summaries = significance.paired_bootstrap(a, b, samples=500, seed=0)

    for summary in summaries.values():
        assert summary["a_better_fraction"] >= 0.99
        assert summary["ci95"][0] > 0
        assert "A is significantly better" in significance.conclusion("bleu", summary)
    # The observed corpus BLEU is exactly SacreBLEU's, as in evaluate_model.py.
    assert summaries["bleu"]["a"] == pytest.approx(
        sacrebleu.corpus_bleu(better, [references]).score
    )
    assert summaries["rougeL"]["a"] == pytest.approx(0.75 * 100 + 0.25 * 20)


def test_a_reordered_file_gives_the_same_result(tmp_path: Path, references: list[str]) -> None:
    predictions = questions(60, seed=4)
    a = significance.load_predictions(write_run(tmp_path / "a", IDS, references, predictions))
    b = significance.load_predictions(
        write_run(tmp_path / "b", IDS[::-1], references[::-1], predictions[::-1])
    )

    assert significance.paired_bootstrap(a, b, samples=100, seed=0)["bleu"]["tie_fraction"] == 1


def test_mismatched_ids_are_refused(tmp_path: Path, references: list[str]) -> None:
    a = write_run(tmp_path / "a", IDS, references, references)
    b = write_run(tmp_path / "b", IDS[:-1] + ["other"], references, references)

    with pytest.raises(ValueError, match="1 ids are only in A and 1 only in B"):
        significance.paired_bootstrap(
            significance.load_predictions(a), significance.load_predictions(b), 10, 0
        )
    with pytest.raises(SystemExit, match="not scored on the same questions"):
        significance.main(["--a", str(a), "--b", str(b), "--out", str(tmp_path)])


def test_duplicate_ids_are_refused(tmp_path: Path, references: list[str]) -> None:
    folder = write_run(tmp_path / "a", ["q1", "q1"], references[:2], references[:2])

    with pytest.raises(ValueError, match="appears twice"):
        significance.load_predictions(folder)


def test_main_saves_the_result(
    tmp_path: Path, references: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    a = write_run(tmp_path / "run-a", IDS, references, references)
    b = write_run(tmp_path / "run-b", IDS, references, questions(60, seed=5))

    significance.main(["--a", str(a), "--b", str(b), "--samples", "200", "--out", str(tmp_path)])

    saved = json.loads((tmp_path / "significance__run-a__vs__run-b.json").read_text("utf-8"))
    assert saved["samples"] == 200 and saved["n_questions"] == 60
    assert set(saved["metrics"]) == {"rougeL", "bleu"}
    output = capsys.readouterr().out
    assert "A is better in 100.0% of samples" in output
    assert "95% CI of the difference [+" in output

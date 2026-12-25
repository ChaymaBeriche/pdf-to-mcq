"""Tests for the command line, with a fake pipeline."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

import mcqgen.cli as cli
from mcqgen.config import PipelineConfig
from mcqgen.export import to_csv, to_gift
from mcqgen.extraction import PageRangeError
from mcqgen.pipeline import DONE, STAGES
from mcqgen.schemas import Quiz
from tests.conftest import make_quiz

runner = CliRunner()


@pytest.mark.parametrize(
    ("text", "expected"), [("10-25", (10, 25)), ("12", (12, 12)), (" 3 - 4 ", (3, 4))]
)
def test_parse_page_range(text: str, expected: tuple[int, int]) -> None:
    assert cli.parse_page_range(text) == expected


@pytest.mark.parametrize("text", ["", "a-b", "10-", "-5", "1-2-3", "0-4", "9-3", "2,5"])
def test_parse_page_range_rejects(text: str) -> None:
    with pytest.raises(ValueError, match="invalid page range"):
        cli.parse_page_range(text)


class FakePipeline:
    def __init__(self, quiz: Quiz, error: Exception | None = None) -> None:
        self.quiz = quiz
        self.error = error
        self.config: PipelineConfig | None = None
        self.verbose: bool | None = None
        self.calls: list[tuple] = []

    def generate_quiz(self, pdf_path, n_questions, page_range=None, progress=None) -> Quiz:
        self.calls.append((Path(pdf_path).name, n_questions, page_range))
        if self.error is not None:
            raise self.error
        for i, stage in enumerate(STAGES):
            progress(stage, i / len(STAGES))
        progress(DONE, 1.0)
        return self.quiz


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    path = tmp_path / "lecture.pdf"
    path.write_bytes(b"%PDF-1.7")
    return path


def install(monkeypatch: pytest.MonkeyPatch, fake: FakePipeline) -> FakePipeline:
    def make(config: PipelineConfig, verbose: bool = False) -> FakePipeline:
        fake.config = config
        fake.verbose = verbose
        return fake

    monkeypatch.setattr(cli, "make_pipeline", make)
    return fake


def test_generate_writes_gift_and_prints_progress_and_summary(
    tmp_path: Path, pdf: Path, quiz: Quiz, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = install(monkeypatch, FakePipeline(quiz))
    out = tmp_path / "out" / "quiz.gift"

    result = runner.invoke(
        cli.app,
        ["generate", str(pdf), "--n", "3", "--pages", "2-5", "--format", "gift", "--out", str(out)],
    )

    assert result.exit_code == 0, result.output
    assert fake.calls == [("lecture.pdf", 3, (2, 5))]
    assert fake.config == PipelineConfig()  # the shipped configs/pipeline.toml
    assert out.read_text(encoding="utf-8") == to_gift(quiz)
    for stage in STAGES:
        assert f"] {stage}..." in result.output
    assert "Generating up to 3 questions from lecture.pdf (pages 2-5)" in result.output
    assert "Summary" in result.output
    assert "MCQs            2" in result.output
    assert "dropped         no_answer 1" in result.output
    assert f"Wrote 2 MCQs to {out}" in result.output


def test_generate_defaults_to_json_named_after_the_pdf(
    tmp_path: Path, pdf: Path, quiz: Quiz, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = install(monkeypatch, FakePipeline(quiz))
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(cli.app, ["generate", str(pdf)])

    assert result.exit_code == 0, result.output
    assert fake.calls == [("lecture.pdf", 20, None)]
    assert fake.verbose is False
    assert (tmp_path / "lecture.json").exists()


def test_verbose_is_passed_on(pdf: Path, quiz: Quiz, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = install(monkeypatch, FakePipeline(quiz))
    monkeypatch.chdir(pdf.parent)

    result = runner.invoke(cli.app, ["generate", str(pdf), "--verbose"])

    assert result.exit_code == 0, result.output
    assert fake.verbose is True


def test_generate_csv_with_custom_config(
    tmp_path: Path, pdf: Path, quiz: Quiz, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = install(monkeypatch, FakePipeline(quiz))
    config = tmp_path / "custom.toml"
    config.write_text("[filtering]\nmin_f1 = 0.7\n", encoding="utf-8")
    out = tmp_path / "quiz.csv"

    args = ["generate", str(pdf), "--format", "csv", "--out", str(out), "--config", str(config)]
    result = runner.invoke(cli.app, args)

    assert result.exit_code == 0, result.output
    assert fake.config.filtering.min_f1 == 0.7
    assert out.read_text(encoding="utf-8") == to_csv(quiz)


def test_bad_page_range_is_a_usage_error(
    pdf: Path, quiz: Quiz, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = install(monkeypatch, FakePipeline(quiz))

    result = runner.invoke(cli.app, ["generate", str(pdf), "--pages", "9-3"])

    assert result.exit_code == 2
    assert "invalid page range" in result.output
    assert fake.calls == []


def test_page_range_beyond_the_document(
    pdf: Path, quiz: Quiz, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = PageRangeError("page range 10-25 is not within the document's pages 1-8")
    install(monkeypatch, FakePipeline(quiz, error))

    result = runner.invoke(cli.app, ["generate", str(pdf), "--pages", "10-25"])

    assert result.exit_code == 1
    assert "not within the document's pages 1-8" in result.output


def test_unknown_config_key_fails_before_running(
    tmp_path: Path, pdf: Path, quiz: Quiz, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = install(monkeypatch, FakePipeline(quiz))
    config = tmp_path / "bad.toml"
    config.write_text("[ranking]\nlambda = 0.5\n", encoding="utf-8")

    result = runner.invoke(cli.app, ["generate", str(pdf), "--config", str(config)])

    assert result.exit_code == 2
    assert "unknown key 'lambda' in [ranking]" in result.output
    assert fake.calls == []


def test_no_mcq_writes_nothing(tmp_path: Path, pdf: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, FakePipeline(make_quiz([])))
    out = tmp_path / "quiz.gift"

    result = runner.invoke(cli.app, ["generate", str(pdf), "--format", "gift", "--out", str(out)])

    assert result.exit_code == 1
    assert "No MCQ could be generated" in result.output
    assert not out.exists()


def test_missing_pdf_and_bad_format(tmp_path: Path) -> None:
    missing = runner.invoke(cli.app, ["generate", str(tmp_path / "absent.pdf")])
    assert missing.exit_code == 2

    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF")
    bad = runner.invoke(cli.app, ["generate", str(pdf), "--format", "docx"])
    assert bad.exit_code == 2


def test_shortfall_is_reported(
    tmp_path: Path, pdf: Path, quiz: Quiz, monkeypatch: pytest.MonkeyPatch
) -> None:
    quiz.stats.requested = 10
    quiz.stats.shortfall = "requested 10, produced 2: document too small or too many drops"
    install(monkeypatch, FakePipeline(quiz))

    result = runner.invoke(cli.app, ["generate", str(pdf), "--out", str(tmp_path / "q.json")])

    assert result.exit_code == 0, result.output
    assert "MCQs            2 of 10 requested" in result.output
    assert (
        "Warning: requested 10, produced 2: document too small or too many drops" in result.output
    )


def test_summary_shows_accepted_and_surplus_separately(quiz: Quiz) -> None:
    # sample 3.pdf with --n 10: 15 accepted first + 1 recovered = 16 accepted, 10 kept, 6
    # built but not among the 10 best-ranked.
    s = quiz.stats
    s.requested, s.selected, s.questions_generated = 10, 20, 26
    s.accepted_first, s.recovered, s.duplicates, s.accepted, s.mcqs = 15, 1, 0, 16, 10
    s.dropped = {"surplus": 6, "not_answerable": 3, "answer_leak": 1}

    text = cli.summary(quiz, {})

    assert "15 accepted first, 1 recovered, 0 duplicates -> 16 accepted" in text
    assert "MCQs            10 of 10 requested (16 built, 6 surplus)" in text
    assert "dropped         not_answerable 3, answer_leak 1\n" in text + "\n"
    assert "-> 6 accepted" not in text

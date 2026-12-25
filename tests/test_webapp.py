"""Tests for the Streamlit app's logic (mcqgen.webapp), without Streamlit or models."""

from pathlib import Path

import pymupdf
import pytest

from mcqgen import webapp
from mcqgen.extraction import PageRangeError
from mcqgen.schemas import MCQExplanation, Quiz
from tests.conftest import make_quiz

TEXT = "Mitochondria produce most of the chemical energy needed by the cell."


def make_pdf(pages: list[str]) -> bytes:
    """A PDF with one page per text; an empty text gives a blank page."""
    pdf = pymupdf.open()
    for text in pages:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


def no_mcq_quiz() -> Quiz:
    """A run that read sentences but produced no MCQ."""
    quiz = make_quiz([])
    quiz.stats.sentences_kept = 20
    return quiz


class FakePipeline:
    def __init__(self, quiz: Quiz | None = None, error: Exception | None = None) -> None:
        self.quiz = quiz
        self.error = error
        self.calls: list[tuple[Path, int, tuple[int, int] | None]] = []
        self.existed: list[bool] = []

    def generate_quiz(self, pdf_path, n_questions, page_range=None, progress=None) -> Quiz:
        path = Path(pdf_path)
        self.calls.append((path, n_questions, page_range))
        self.existed.append(path.is_file() and path.read_bytes().startswith(b"%PDF"))
        if progress is not None:
            progress("extraction", 0.0)
        if self.error is not None:
            raise self.error
        if progress is not None:
            progress("done", 1.0)
        return self.quiz


def test_page_count() -> None:
    assert webapp.page_count(make_pdf([TEXT, TEXT, ""])) == 3


@pytest.mark.parametrize("data", [b"", b"hello", b"%PDF-1.7 truncated garbage", b"\x89PNG\r\n"])
def test_page_count_rejects_what_is_not_a_pdf(data: bytes) -> None:
    with pytest.raises(webapp.AppError, match="not a readable PDF"):
        webapp.page_count(data)


def test_parse_page_range() -> None:
    assert webapp.parse_page_range(2, 3, 5) == (2, 3)
    assert webapp.parse_page_range(1, 5, 5) is None  # every page


@pytest.mark.parametrize(("first", "last"), [(0, 2), (3, 2), (2, 6)])
def test_parse_page_range_rejects(first: int, last: int) -> None:
    with pytest.raises(webapp.AppError, match="Invalid page range .* has 5 pages"):
        webapp.parse_page_range(first, last, 5)


def test_text_chars_counts_only_the_pages_read() -> None:
    data = make_pdf(["", TEXT])
    assert webapp.text_chars(data, (1, 1)) == 0
    assert webapp.text_chars(data, None) == len(TEXT.replace(" ", ""))


def test_temporary_pdf_is_deleted_after_an_error() -> None:
    with pytest.raises(RuntimeError), webapp.temporary_pdf(b"%PDF-1.7") as path:
        assert path.read_bytes() == b"%PDF-1.7"
        raise RuntimeError("boom")
    assert not path.exists()


def test_generate_runs_on_a_temporary_copy_named_after_the_upload(quiz: Quiz) -> None:
    fake = FakePipeline(quiz)
    progress: list[str] = []

    result = webapp.generate(
        fake, make_pdf([TEXT, TEXT]), 7, (2, 2), lambda s, f: progress.append(s), "notes.pdf"
    )

    ((path, n, pages),) = fake.calls
    assert (n, pages, fake.existed) == (7, (2, 2), [True])
    assert not path.exists()
    assert result.metadata.source == "notes.pdf"
    assert result.mcqs == quiz.mcqs
    assert progress == ["extraction", "done"]


def test_generate_reads_every_page_for_a_full_range(quiz: Quiz) -> None:
    fake = FakePipeline(quiz)
    webapp.generate(fake, make_pdf([TEXT, TEXT]), 5, (1, 2))
    assert fake.calls[0][2] is None


def test_generate_deletes_the_temporary_file_when_the_pipeline_fails() -> None:
    fake = FakePipeline(error=RuntimeError("model crashed"))
    with pytest.raises(RuntimeError, match="model crashed"):
        webapp.generate(fake, make_pdf([TEXT]), 5)
    assert fake.existed == [True]
    assert not fake.calls[0][0].exists()


def test_generate_explains_problems(quiz: Quiz) -> None:
    with pytest.raises(webapp.AppError, match="not a readable PDF"):
        webapp.generate(FakePipeline(quiz), b"plain text", 5)
    with pytest.raises(webapp.AppError, match="Invalid page range"):
        webapp.generate(FakePipeline(quiz), make_pdf([TEXT]), 5, (1, 3))
    with pytest.raises(webapp.AppError, match="No text was found in page 1.*scanned"):
        webapp.generate(FakePipeline(quiz), make_pdf(["", TEXT]), 5, (1, 1))
    with pytest.raises(webapp.AppError, match="No question could be generated from this PDF"):
        webapp.generate(FakePipeline(no_mcq_quiz()), make_pdf([TEXT]), 5)

    error = PageRangeError("page range 4-4 is not within the document's pages 1-1")
    with pytest.raises(webapp.AppError, match="Invalid page range: page range 4-4"):
        webapp.generate(FakePipeline(error=error), make_pdf([TEXT]), 5)


def test_generate_reports_no_usable_text(quiz: Quiz) -> None:
    empty = make_quiz([])  # no sentence kept
    with pytest.raises(webapp.AppError, match="No text was found"):
        webapp.generate(FakePipeline(empty), make_pdf([TEXT]), 5)


def test_build_pipeline_explains_a_missing_model() -> None:
    with pytest.raises(webapp.AppError, match="not found at outputs/nope"):
        webapp.build_pipeline("outputs/nope")


def test_included_and_exports(quiz: Quiz) -> None:
    kept = webapp.included(quiz, {0})

    assert [m.question for m in kept.mcqs] == ["Which organelle makes ATP?"]
    assert len(quiz.mcqs) == 2  # the quiz itself is unchanged
    files = webapp.exports(kept)
    assert [f.file_name for f in files.values()] == ["lecture.json", "lecture.csv", "lecture.gift"]
    assert "ratio" not in files["gift"].text and "organelle" in files["csv"].text


def test_score(quiz: Quiz) -> None:
    mcqs = dict(enumerate(quiz.mcqs))  # correct options: 0 and 1

    assert webapp.score(mcqs, {0: 0, 1: 1}).correct == 2
    result = webapp.score(mcqs, {0: 0, 1: 3})
    assert (result.correct, result.total, result.right) == (1, 2, {0: True, 1: False})
    unanswered = webapp.score(mcqs, {0: None})
    assert (unanswered.correct, unanswered.unanswered) == (0, 2)


def test_explanation_rows(quiz: Quiz) -> None:
    mcq = quiz.mcqs[0]
    assert webapp.explanation_rows(mcq) == [("Answer type", "CONCEPT (noun chunk)")]

    mcq.explanation = MCQExplanation(
        relevance=0.8123, tfidf=0.41, centrality=0.77, mmr_rank=2, flags=("pronoun_subject",),
        qa_answer="slope", qa_score=0.912, f1=1.0, attempt=2,
    )  # fmt: skip
    rows = dict(webapp.explanation_rows(mcq))
    assert rows["Relevance"] == "0.812"
    assert rows["Flags"] == "pronoun subject"
    assert rows["QA model's answer"] == "slope"
    assert (rows["QA confidence"], rows["F1 with the answer"]) == ("0.91", "1.00")
    assert rows["Answer tried"] == "second chance (2)"


def test_md_escapes_markdown_and_latex() -> None:
    assert webapp.md("a*b_$x$ {1}") == r"a\*b\_\$x\$ \{1\}"

"""What the Streamlit app (app/streamlit_app.py) does, apart from drawing it.

Checking the upload, running the pipeline on a temporary copy of it, choosing the questions
to export, scoring the quiz and formatting why a question was chosen. Nothing here imports
Streamlit or loads a model, so it is tested on its own, and the app's tests replace
``build_pipeline`` with a fake.
"""

import os
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import pymupdf

from mcqgen.config import load_config
from mcqgen.export import to_csv, to_gift, to_json
from mcqgen.extraction import PageRangeError, check_page_range
from mcqgen.review import ReviewConfig
from mcqgen.schemas import MCQ, Quiz

if TYPE_CHECKING:
    from mcqgen.pipeline import ProgressCallback

# Label shown in the sidebar -> question generation model folder (relative to the project).
MODELS = {
    "t5-base (best quality)": "outputs/t5-base-window/final",
    "t5-small (faster)": "outputs/t5-small-window/final",
}
DEFAULT_MODEL = "t5-base (best quality)"

# Progress bar text for each stage the pipeline reports (pipeline.STAGES, then "done").
STAGE_LABELS = {
    "extraction": "Reading the PDF",
    "segmentation": "Splitting sentences",
    "ranking": "Ranking sentences",
    "answers": "Choosing answers",
    "questions": "Writing and checking questions",
    "distractors": "Choosing wrong options",
    "done": "Done",
}

# Fewer characters than this in the pages to read: no text layer, probably scanned.
MIN_TEXT_CHARS = 25

NOT_A_PDF = "This file is not a readable PDF. Please upload a PDF document."
NO_TEXT = (
    "No text was found in {where}. The PDF is probably scanned (pages are images): "
    "run it through OCR first, or choose other pages."
)
NO_MCQ = (
    "No question could be generated from {where}: the text is too short or no sentence "
    "passed the quality checks. Try more pages or another document."
)
MODEL_MISSING = (
    "The question generation model was not found at {path}. Train it or download it first, "
    "or choose the other model."
)


class AppError(Exception):
    """A problem to show the user as is: its message is written for them."""


class QuizMaker(Protocol):
    def generate_quiz(
        self,
        pdf_path: str | Path,
        n_questions: int,
        page_range: tuple[int, int] | None = None,
        progress: "ProgressCallback | None" = None,
    ) -> Quiz: ...


def review_config() -> ReviewConfig:
    """The review thresholds of configs/pipeline.toml (``[review]``)."""
    return load_config().review


def build_pipeline(model_path: str) -> QuizMaker:
    """The pipeline with ``configs/pipeline.toml`` and the question generation model at
    ``model_path``. Models load on first use, not here."""
    from mcqgen.cli import quiet_libraries
    from mcqgen.pipeline import Pipeline

    quiet_libraries()
    config = load_config()
    config = replace(config, qg=replace(config.qg, model_path=model_path))
    if not config.qg.resolved_model_path().is_dir():
        raise AppError(MODEL_MISSING.format(path=model_path))
    return Pipeline(config, show_progress=False)


# --- The upload --------------------------------------------------------------------------------


def page_count(data: bytes) -> int:
    """Pages of the PDF in ``data``; ``AppError`` when it is not a PDF or has no page."""
    if not data.lstrip()[:5].startswith(b"%PDF"):
        raise AppError(NOT_A_PDF)
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            n_pages = pdf.page_count if pdf.is_pdf else 0
    except Exception as error:  # damaged or not a PDF: pymupdf raises several types
        raise AppError(NOT_A_PDF) from error
    if n_pages < 1:
        raise AppError(NOT_A_PDF)
    return n_pages


def describe_pages(page_range: tuple[int, int] | None) -> str:
    if page_range is None:
        return "this PDF"
    first, last = page_range
    return f"page {first}" if first == last else f"pages {first}-{last}"


def parse_page_range(first: int, last: int, n_pages: int) -> tuple[int, int] | None:
    """(first, last) checked against the document; None when it covers every page."""
    try:
        check_page_range((first, last), n_pages)
    except PageRangeError:
        raise AppError(
            f"Invalid page range {first}-{last}: this PDF has {n_pages} pages, and the first "
            "page must not be after the last."
        ) from None
    return None if (first, last) == (1, n_pages) else (first, last)


def text_chars(data: bytes, page_range: tuple[int, int] | None) -> int:
    """Characters of text (whitespace excluded) in the pages to read."""
    with pymupdf.open(stream=data, filetype="pdf") as pdf:
        first, last = page_range or (1, pdf.page_count)
        return sum(
            len("".join(pdf[number - 1].get_text().split())) for number in range(first, last + 1)
        )


@contextmanager
def temporary_pdf(data: bytes) -> Iterator[Path]:
    """A temporary file holding ``data``, deleted on leaving, also after an error.

    Closed before it is used, so that it can be opened again on Windows.
    """
    handle, name = tempfile.mkstemp(prefix="mcqgen-", suffix=".pdf")
    path = Path(name)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
        yield path
    finally:
        path.unlink(missing_ok=True)


def generate(
    pipeline: QuizMaker,
    data: bytes,
    n_questions: int,
    page_range: tuple[int, int] | None = None,
    progress: "ProgressCallback | None" = None,
    source_name: str | None = None,
) -> Quiz:
    """Run the pipeline on an uploaded PDF; ``source_name`` (the upload's file name)
    replaces the temporary file's name in the quiz's metadata.

    Raises ``AppError`` for a file that is not a PDF, a bad page range, pages without
    text and a run that produced no MCQ.
    """
    n_pages = page_count(data)
    if page_range is not None:
        page_range = parse_page_range(*page_range, n_pages)
    where = describe_pages(page_range)
    if text_chars(data, page_range) < MIN_TEXT_CHARS:
        raise AppError(NO_TEXT.format(where=where))
    with temporary_pdf(data) as path:
        try:
            quiz = pipeline.generate_quiz(path, n_questions, page_range, progress=progress)
        except PageRangeError as error:
            raise AppError(f"Invalid page range: {error}.") from None
    if source_name:
        quiz = replace(quiz, metadata=replace(quiz.metadata, source=source_name))
    if quiz.stats.sentences_kept == 0 and not quiz.mcqs:
        raise AppError(NO_TEXT.format(where=where))
    if not quiz.mcqs:
        raise AppError(NO_MCQ.format(where=where))
    return quiz


# --- Review, export and quiz -------------------------------------------------------------------


def included(quiz: Quiz, excluded: set[int]) -> Quiz:
    """The quiz without the MCQs whose index is in ``excluded``."""
    return replace(quiz, mcqs=[m for i, m in enumerate(quiz.mcqs) if i not in excluded])


@dataclass(frozen=True)
class Export:
    label: str
    file_name: str
    mime: str
    text: str


def exports(quiz: Quiz) -> dict[str, Export]:
    """The quiz as JSON, CSV and GIFT, named after its source PDF."""
    stem = Path(quiz.metadata.source).stem or "quiz"
    return {
        "json": Export("JSON", f"{stem}.json", "application/json", to_json(quiz)),
        "csv": Export("CSV", f"{stem}.csv", "text/csv", to_csv(quiz)),
        "gift": Export("GIFT (Moodle)", f"{stem}.gift", "text/plain", to_gift(quiz)),
    }


@dataclass(frozen=True)
class Score:
    """Correct answers out of ``total``; ``right`` and ``answered`` by MCQ index."""

    correct: int
    total: int
    right: dict[int, bool]
    answered: frozenset[int]

    @property
    def unanswered(self) -> int:
        return self.total - len(self.answered)


def score(mcqs: Mapping[int, MCQ], answers: Mapping[int, int | None]) -> Score:
    """Score the answers (option index, or None when unanswered) to the MCQs, both by MCQ
    index; an unanswered question counts as wrong."""
    right = {i: answers.get(i) == mcq.correct_index for i, mcq in mcqs.items()}
    answered = frozenset(i for i in mcqs if answers.get(i) is not None)
    return Score(sum(right.values()), len(mcqs), right, answered)


def explanation_rows(mcq: MCQ) -> list[tuple[str, str]]:
    """Why the MCQ was chosen, as (label, value) rows to show."""
    answer = mcq.answer
    rows = [("Answer type", f"{answer.answer_type} ({answer.source.replace('_', ' ')})")]
    e = mcq.explanation
    if e is None:
        return rows
    rows = [
        ("Relevance", f"{e.relevance:.3f}"),
        ("TF-IDF", f"{e.tfidf:.3f} (normalised in its section: {e.tfidf_norm:.2f})"),
        ("Centrality", f"{e.centrality:.3f} (normalised in its section: {e.centrality_norm:.2f})"),
        ("MMR rank in section", str(e.mmr_rank)),
        ("Flags", ", ".join(f.replace("_", " ") for f in e.flags) or "none"),
        *rows,
        ("QA model's answer", e.qa_answer if e.qa_answer is not None else "(no answer)"),
        ("QA confidence", "-" if e.qa_score is None else f"{e.qa_score:.2f}"),
        ("F1 with the answer", "-" if e.f1 is None else f"{e.f1:.2f}"),
        ("Answer tried", "first" if e.attempt == 1 else f"second chance ({e.attempt})"),
    ]
    return rows


_MARKDOWN_SPECIAL = "\\`*_{}[]()#+-.!|>$~<"


def md(text: str) -> str:
    """``text`` with Markdown's (and Streamlit's LaTeX ``$``) special characters escaped."""
    return "".join("\\" + c if c in _MARKDOWN_SPECIAL else c for c in text)

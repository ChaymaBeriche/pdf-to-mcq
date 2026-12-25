"""Tests for app/streamlit_app.py with Streamlit's AppTest and a fake pipeline (no models)."""

import csv
import io
import json
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from mcqgen import webapp
from mcqgen.schemas import Quiz
from tests.conftest import make_mcq, make_quiz
from tests.test_webapp import TEXT, FakePipeline, make_pdf, no_mcq_quiz

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
PDF = make_pdf([TEXT, TEXT, TEXT])


def three_questions() -> Quiz:
    return make_quiz(
        [
            make_mcq("Which organelle makes ATP?", ["ribosome", "mitochondria", "a", "b"], 1, 1),
            make_mcq("What do plants capture light with?", ["chlorophyll", "x", "y", "z"], 0, 2),
            make_mcq("What separates the nucleus?", ["p", "q", "membrane", "r"], 2, 3),
        ]
    )


class Models:
    """Stands in for ``webapp.build_pipeline``: hands out the fake, noting the model asked."""

    def __init__(self, fake: FakePipeline) -> None:
        self.fake = fake
        self.paths: list[str] = []

    def __call__(self, model_path: str) -> FakePipeline:
        self.paths.append(model_path)
        return self.fake


@pytest.fixture
def models(monkeypatch: pytest.MonkeyPatch) -> Models:
    models = Models(FakePipeline(three_questions()))
    monkeypatch.setattr(webapp, "build_pipeline", models)
    st.cache_resource.clear()  # no pipeline cached by an earlier test
    yield models
    st.cache_resource.clear()


def start() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    assert not at.exception
    return at


def upload(at: AppTest, data: bytes = PDF, name: str = "lecture.pdf") -> AppTest:
    at.file_uploader(key="upload").set_value((name, data, "application/pdf"))
    at.run()
    return at


def generate(at: AppTest) -> AppTest:
    at.button(key="generate").click()
    at.run()
    assert not at.exception
    return at


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def score(at: AppTest) -> str:
    return next(m.value for m in at.metric if m.label == "Score")


def test_app_loads_without_a_quiz(models: Models) -> None:
    at = start()

    assert at.title[0].value == "MCQ generator"
    assert "Upload a PDF" in at.info[0].value
    assert at.button(key="generate").disabled
    assert at.session_state["quiz"] is None
    assert at.slider(key="n_questions").value == 10
    assert at.selectbox(key="model").value == "t5-base (best quality)"
    assert models.paths == []  # nothing built before Generate


def test_generate_fills_session_state(models: Models) -> None:
    at = generate(upload(start()))

    quiz = at.session_state["quiz"]
    assert [m.question for m in quiz.mcqs] == [m.question for m in three_questions().mcqs]
    assert quiz.metadata.source == "lecture.pdf"  # not the temporary file's name
    assert models.paths == ["outputs/t5-base-window/final"]
    ((path, n, pages),) = models.fake.calls
    assert (n, pages) == (10, None)
    assert at.session_state["error"] is None
    assert set(at.session_state["exports"]) == {"json", "csv", "gift"}
    assert len(at.checkbox) == 1 + 3  # "only some pages" + one exclude box per question
    assert len(at.download_button) == 3

    # A rerun keeps the quiz and does not run the pipeline again.
    at.run()
    assert at.session_state["quiz"] is quiz
    assert len(models.fake.calls) == 1


def test_model_page_range_and_count_are_passed_on(models: Models) -> None:
    at = upload(start())
    at.selectbox(key="model").set_value("t5-small (faster)")
    at.slider(key="n_questions").set_value(5)
    at.checkbox(key="use_range").check()
    at.run()
    at.number_input(key="first_page").set_value(2)
    at.run()
    generate(at)

    assert models.paths == ["outputs/t5-small-window/final"]
    assert [call[1:] for call in models.fake.calls] == [(5, (2, 3))]


def test_invalid_page_range_disables_generate(models: Models) -> None:
    at = upload(start())
    at.checkbox(key="use_range").check()
    at.run()
    at.number_input(key="first_page").set_value(3)
    at.number_input(key="last_page").set_value(5)
    at.run()

    assert "Invalid page range 3-5: this PDF has 3 pages" in at.error[0].value
    assert at.button(key="generate").disabled


def test_not_a_pdf_is_explained(models: Models) -> None:
    at = upload(start(), b"just some text", "notes.pdf")

    assert "not a readable PDF" in at.error[0].value
    assert at.button(key="generate").disabled


def test_scanned_pdf_is_explained(models: Models) -> None:
    at = generate(upload(start(), make_pdf(["", ""])))

    assert "No text was found in this PDF" in at.error[0].value
    assert at.session_state["quiz"] is None
    assert models.fake.calls == []  # stopped before running the pipeline


def test_no_mcq_is_explained(models: Models) -> None:
    models.fake.quiz = no_mcq_quiz()
    at = generate(upload(start()))

    assert "No question could be generated" in at.error[0].value
    assert at.session_state["quiz"] is None


def test_shortfall_is_shown(models: Models) -> None:
    quiz = three_questions()
    quiz.stats.requested = 10
    quiz.stats.shortfall = "requested 10, produced 3: document too small or too many drops"
    models.fake.quiz = quiz
    at = generate(upload(start()))

    assert at.warning[0].value.startswith("Requested 10, produced 3")


def test_excluding_a_question_removes_it_from_the_exports(models: Models) -> None:
    at = generate(upload(start()))
    qid = at.session_state["quiz_id"]

    at.checkbox(key=f"exclude-{qid}-0").check()
    at.run()

    assert at.session_state["excluded"] == {0}
    exports = at.session_state["exports"]
    questions = [m["question"] for m in json.loads(exports["json"])["mcqs"]]
    assert questions == ["What do plants capture light with?", "What separates the nucleus?"]
    rows = list(csv.reader(io.StringIO(exports["csv"])))
    assert [r[0] for r in rows[1:]] == questions
    assert "organelle" not in exports["gift"] and "::Q2:: What separates" in exports["gift"]

    at.checkbox(key=f"exclude-{qid}-0").uncheck()
    at.run()
    assert at.session_state["excluded"] == set()
    assert "organelle" in at.session_state["exports"]["gift"]


def test_quiz_scoring_and_try_again(models: Models) -> None:
    at = generate(upload(start()))
    qid = at.session_state["quiz_id"]
    # Correct options: 1, 0, 2. One right, one wrong, one unanswered.
    at.radio(key=f"answer-{qid}-0-0").set_value(1)
    at.radio(key=f"answer-{qid}-0-1").set_value(3)
    assert at.radio(key=f"answer-{qid}-0-2").value is None  # no default selection
    button(at, "Submit").click()
    at.run()

    assert at.session_state["submitted"] is True
    assert score(at) == "1 / 3"
    assert len(at.success) == 1
    assert [e.value.split(" (")[0] for e in at.error] == [
        "Wrong. The answer is A. chlorophyll",
        "Wrong. The answer is C. membrane",
    ]
    assert any("1 unanswered" in c.value for c in at.caption)

    at.button(key="try_again").click()
    at.run()

    assert at.session_state["submitted"] is False
    assert at.session_state["attempt"] == 1
    assert all(at.radio(key=f"answer-{qid}-1-{i}").value is None for i in range(3))
    assert "Score" not in [m.label for m in at.metric]


def test_quiz_leaves_out_excluded_questions(models: Models) -> None:
    at = generate(upload(start()))
    qid = at.session_state["quiz_id"]
    at.checkbox(key=f"exclude-{qid}-1").check()
    at.run()

    at.radio(key=f"answer-{qid}-0-0").set_value(1)
    at.radio(key=f"answer-{qid}-0-2").set_value(2)
    button(at, "Submit").click()
    at.run()

    assert len(at.radio) == 2
    assert score(at) == "2 / 2"


def test_temporary_file_is_deleted_when_the_pipeline_raises(models: Models) -> None:
    models.fake.error = RuntimeError("CUDA out of memory")
    at = generate(upload(start()))

    ((path, _, _),) = models.fake.calls
    assert models.fake.existed == [True]  # the PDF was there while the pipeline ran
    assert not path.exists()
    assert "Something went wrong" in at.error[0].value
    assert at.session_state["quiz"] is None


def test_a_new_generation_replaces_the_quiz_and_resets_its_state(models: Models) -> None:
    at = generate(upload(start()))
    at.checkbox(key="exclude-1-2").check()
    at.run()

    models.fake.quiz = make_quiz(three_questions().mcqs[:1])
    generate(at)

    assert at.session_state["quiz_id"] == 2
    assert len(at.session_state["quiz"].mcqs) == 1
    assert at.session_state["excluded"] == set()

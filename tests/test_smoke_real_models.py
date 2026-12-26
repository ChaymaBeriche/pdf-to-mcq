"""End-to-end smoke test of the real pipeline: spaCy, MiniLM, the fine-tuned T5 and the QA model.

Every other test replaces the models with fakes, which checks the logic but not that the real
models work together. This test closes that gap. It is marked ``models`` because it needs the
fine-tuned model in outputs/ and the downloaded Hugging Face models, so CI leaves it out
(pytest -m "not models"). Run it locally with:

    uv run pytest -m models
"""

from pathlib import Path

import pymupdf
import pytest

from mcqgen.config import PipelineConfig
from mcqgen.pipeline import Pipeline

pytestmark = pytest.mark.models

# Original text written for this test, so the repository holds no third-party content.
LECTURE = (
    "Photosynthesis is the process by which green plants convert light energy into chemical "
    "energy. It takes place mainly in the leaves, inside organelles called chloroplasts. "
    "Chloroplasts contain a green pigment called chlorophyll, which absorbs red and blue light. "
    "During the light reactions, water molecules are split and oxygen is released into the air. "
    "The energy captured from light is stored in two molecules called ATP and NADPH. "
    "In the Calvin cycle, the plant uses ATP and NADPH to fix carbon dioxide into sugars. "
    "The enzyme Rubisco catalyses the first step of carbon fixation in the Calvin cycle. "
    "Rubisco is often described as the most abundant protein on Earth. "
    "Plants open small pores called stomata to take in carbon dioxide from the atmosphere. "
    "When stomata are open, the plant also loses water through a process called transpiration. "
    "Cellular respiration releases the chemical energy stored in sugars for the cell to use. "
    "Respiration takes place in the mitochondria and consumes oxygen. "
    "Glucose produced by photosynthesis can be stored as starch in roots and seeds. "
    "Some plants in hot, dry climates use a variant called C4 photosynthesis to save water. "
    "The scientist Jan Ingenhousz showed in 1779 that plants need light to produce oxygen."
)


@pytest.fixture
def lecture_pdf(tmp_path: Path) -> Path:
    """A one-page PDF holding the lecture text."""
    path = tmp_path / "lecture.pdf"
    document = pymupdf.open()
    page = document.new_page()
    leftover = page.insert_textbox(pymupdf.Rect(72, 72, 523, 770), LECTURE, fontsize=11)
    assert leftover >= 0, "the lecture text does not fit on the page"
    document.save(path)
    document.close()
    return path


def test_real_pipeline_produces_valid_mcqs(lecture_pdf: Path) -> None:
    config = PipelineConfig()
    model_path = config.qg.resolved_model_path()
    if not model_path.is_dir():
        pytest.skip(f"fine-tuned model not found at {model_path}; train it first")

    quiz = Pipeline(config, show_progress=False).generate_quiz(lecture_pdf, n_questions=3)

    assert quiz.mcqs, f"the real pipeline produced no MCQ; stats: {quiz.stats}"
    for mcq in quiz.mcqs:
        assert mcq.question.endswith("?")
        assert len(mcq.options) == 4
        assert len({option.lower() for option in mcq.options}) == 4, "options must be distinct"
        assert mcq.options[mcq.correct_index] == mcq.answer.text
        assert mcq.answer.text.lower() not in mcq.question.lower(), "the answer leaks"
        assert mcq.page == 1

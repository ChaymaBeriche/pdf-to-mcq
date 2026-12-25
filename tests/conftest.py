"""Fixtures shared by the export and CLI tests."""

import pytest

from mcqgen.config import PipelineConfig
from mcqgen.schemas import MCQ, AnswerSpan, Distractor, Quiz, QuizMetadata, QuizStats


def make_mcq(question: str, options: list[str], correct_index: int, page: int) -> MCQ:
    answer_text = options[correct_index]
    sentence = f"Here {answer_text} is explained."
    start = sentence.index(answer_text)
    return MCQ(
        question=question,
        answer=AnswerSpan(answer_text, start, start + len(answer_text), "CONCEPT", "noun_chunk", 1),
        distractors=[
            Distractor(text, 0.5, "pool") for i, text in enumerate(options) if i != correct_index
        ],
        options=options,
        correct_index=correct_index,
        sentence=sentence,
        page=page,
        section_index=0,
    )


def make_quiz(mcqs: list[MCQ]) -> Quiz:
    metadata = QuizMetadata(
        source="lecture.pdf",
        page_range=(2, 5),
        n_requested=3,
        qg_model_path="outputs/t5-base-window/final",
        config=PipelineConfig().to_dict(),
        git_commit="abc123",
        git_dirty=False,
        created_at="2026-12-25T10:00:00+00:00",
        version="0.1.0",
    )
    stats = QuizStats(
        pages=4, requested=3, selected=3, mcqs=len(mcqs), dropped={"no_answer": 3 - len(mcqs)}
    )
    return Quiz(mcqs=mcqs, metadata=metadata, stats=stats)


@pytest.fixture
def quiz() -> Quiz:
    return make_quiz(
        [
            make_mcq(
                "What does the ratio a:b = c compute?", ["slope", "{x}", "50% #1", "a~b"], 0, 3
            ),
            make_mcq("Which organelle makes ATP?", ["ribosome", "mitochondria", "a", "b"], 1, 4),
        ]
    )

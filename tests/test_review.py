"""Tests for the review helpers: plain-language explanation, review badges and editing."""

import json
from dataclasses import replace

import pytest

from mcqgen.config import PipelineConfig, load_config
from mcqgen.export import to_json
from mcqgen.review import (
    AMBIGUOUS,
    LOW_CONFIDENCE,
    Edit,
    ReviewConfig,
    apply_edit,
    apply_edits,
    needs_review,
    plain_explanation,
    validate_edit,
)
from mcqgen.schemas import MCQ, MCQExplanation
from tests.conftest import make_mcq, make_quiz

KEY_TERMS = "contains key terms of the document"
CONFIRMED = "The answer was confirmed by a second model."


def explained(answer: str, qa_answer: str | None, **fields) -> MCQ:
    """An MCQ whose correct answer is ``answer``, with an explanation; ``fields`` override
    its defaults (a high-TF-IDF, central sentence whose answer the QA model matched)."""
    mcq = make_mcq("What is it?", [answer, "w1", "w2", "w3"], 0, 3)
    values = dict(
        relevance=0.8, tfidf=5.0, centrality=0.7, mmr_rank=1, tfidf_norm=0.9,
        centrality_norm=0.9, qa_answer=qa_answer, qa_score=0.95, f1=1.0, attempt=1,
    )  # fmt: skip
    values.update(fields)
    mcq.explanation = MCQExplanation(**values)
    return mcq


# --- Plain-language explanation ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("tfidf_norm", "centrality_norm", "expected"),
    [
        (0.9, 0.9, f"Chosen because it {KEY_TERMS} and is close to its main topic."),
        (0.9, 0.1, f"Chosen because it {KEY_TERMS}."),
        (0.1, 0.9, "Chosen because it is close to the document's main topic."),
        (0.1, 0.1, "Chosen as one of the most relevant sentences in its part of the document."),
    ],
)
def test_ranking_sentence(tfidf_norm: float, centrality_norm: float, expected: str) -> None:
    mcq = explained("slope", None, tfidf_norm=tfidf_norm, centrality_norm=centrality_norm)
    assert plain_explanation(mcq) == expected


def test_full_match_with_good_confidence_is_confirmed() -> None:
    assert plain_explanation(explained("slope", "the slope")) == (
        f"Chosen because it {KEY_TERMS} and is close to its main topic. {CONFIRMED}"
    )


def test_shorter_qa_answer_inside_ours_is_confirmed() -> None:
    mcq = explained("ACT dataset", "ACT", f1=0.67, qa_score=0.47)  # as in sample 3
    assert plain_explanation(mcq).endswith(CONFIRMED)
    assert needs_review(mcq) == []


def test_matching_answer_with_low_confidence_is_unsure() -> None:
    mcq = explained("slope", "slope", qa_score=0.2)
    assert plain_explanation(mcq).endswith(
        "A second model found the same answer, but with low confidence."
    )


def test_partial_match() -> None:
    mcq = explained("optical recognition", "table recognition", f1=0.5)
    assert plain_explanation(mcq).endswith("A second model's answer only partly matches it.")


def test_second_choice_answer_shares_the_verification_sentence() -> None:
    mcq = explained("membrane", "membrane", attempt=2)
    assert plain_explanation(mcq).endswith(
        "It was built from a second-choice answer in the sentence, which a second model confirmed."
    )
    no_qa = explained("membrane", None, f1=None, attempt=3)
    assert plain_explanation(no_qa).endswith(
        "It was built from a second-choice answer in the sentence."
    )


def test_pronoun_subject_and_at_most_three_sentences() -> None:
    mcq = explained("membrane", "membrane", attempt=2, flags=("pronoun_subject",))
    text = plain_explanation(mcq)
    assert text.endswith("The sentence refers to something mentioned just before it.")
    assert text.count(". ") == 2  # three sentences


def test_thresholds_come_from_the_config() -> None:
    mcq = explained("slope", None, tfidf_norm=0.5, centrality_norm=0.1)
    assert KEY_TERMS not in plain_explanation(mcq)
    assert KEY_TERMS in plain_explanation(mcq, ReviewConfig(high_tfidf=0.4))


def test_no_explanation_gives_no_text() -> None:
    assert plain_explanation(make_mcq("Q?", ["a", "b", "c", "d"], 0, 1)) == ""


# --- Questions to check ------------------------------------------------------------------------


def test_q4_longer_qa_answer_is_ambiguous() -> None:
    mcq = explained(
        "LATEX Optical Character Recognition",
        "Table Structure Recognition and LATEX Optical Character Recognition",
        f1=0.6,
    )
    assert needs_review(mcq) == [AMBIGUOUS]


def test_shorter_qa_answer_inside_ours_is_not_flagged() -> None:
    assert needs_review(explained("ACT dataset", "ACT", f1=0.67)) == []


def test_extra_stop_words_only_are_not_ambiguous() -> None:
    mcq = explained("Optical Character Recognition", "of the Optical Character Recognition")
    assert needs_review(mcq) == []


def test_low_confidence_is_flagged() -> None:
    assert needs_review(explained("slope", "slope", qa_score=0.12)) == [LOW_CONFIDENCE]
    assert needs_review(explained("slope", "slope", qa_score=0.35)) == []
    assert needs_review(
        explained("slope", "slope", qa_score=0.35), ReviewConfig(low_confidence=0.4)
    ) == [LOW_CONFIDENCE]


def test_both_reasons_and_edited_questions() -> None:
    mcq = explained("ACT", "ACT benchmark suite", qa_score=0.1, f1=0.5)
    assert needs_review(mcq) == [AMBIGUOUS, LOW_CONFIDENCE]
    assert needs_review(replace(mcq, edited=True)) == []


def test_review_config_validation_and_file() -> None:
    with pytest.raises(ValueError, match="low_confidence must be between 0 and 1"):
        ReviewConfig(low_confidence=1.5)
    assert load_config().review == ReviewConfig() == PipelineConfig().review


# --- Editing -----------------------------------------------------------------------------------

ORIGINAL = make_mcq("Which organelle makes ATP?", ["ribosome", "mitochondria", "a", "b"], 1, 4)


def test_valid_edit() -> None:
    edit = Edit("  Which  organelle produces ATP? ", "mitochondria", ("nucleus", "a", "b"))
    assert validate_edit(edit) == []
    assert edit.cleaned().question == "Which organelle produces ATP?"


def test_edit_validation_messages() -> None:
    assert validate_edit(Edit("", " ", ("x", "", "y"))) == [
        "The question is empty.",
        "The correct answer is empty.",
        "Wrong option 2 is empty.",
    ]
    assert validate_edit(Edit("Which organelle", "a", ("b", "c", "d"))) == [
        'The question must end with "?".'
    ]
    assert validate_edit(Edit("Q?", "Mitochondria", ("mitochondria", "c", "d"))) == [
        "The 4 options must all be different (ignoring upper and lower case)."
    ]


def test_apply_edit() -> None:
    edit = Edit("Which organelle produces ATP?", "mitochondria", ("nucleus", "a", "b"))

    mcq = apply_edit(ORIGINAL, edit)

    assert mcq.edited and not ORIGINAL.edited
    assert mcq.question == "Which organelle produces ATP?"
    assert (mcq.options, mcq.correct_index) == (["nucleus", "mitochondria", "a", "b"], 1)
    assert mcq.answer == ORIGINAL.answer  # unchanged answer keeps its span
    assert [(d.text, d.source) for d in mcq.distractors] == [
        ("nucleus", "edited"),
        ("a", "pool"),
        ("b", "pool"),
    ]


def test_apply_edit_changed_answer_offsets() -> None:
    inside = apply_edit(ORIGINAL, Edit("Q?", "explained", ("x", "y", "z")))
    assert (inside.answer.text, inside.answer.source) == ("explained", "edited")
    assert ORIGINAL.sentence[inside.answer.start : inside.answer.end] == "explained"
    outside = apply_edit(ORIGINAL, Edit("Q?", "golgi", ("x", "y", "z")))
    assert (outside.answer.start, outside.answer.end) == (-1, -1)


def test_apply_edits_and_json_records_edited() -> None:
    quiz = make_quiz([ORIGINAL, make_mcq("Second?", ["p", "q", "r", "s"], 0, 5)])
    edited = apply_edits(quiz, {0: Edit("New question?", "mitochondria", ("n", "a", "b"))})

    data = json.loads(to_json(edited))
    assert [(m["question"], m["edited"]) for m in data["mcqs"]] == [
        ("New question?", True),
        ("Second?", False),
    ]
    assert quiz.mcqs[0].question == "Which organelle makes ATP?"  # the original is kept

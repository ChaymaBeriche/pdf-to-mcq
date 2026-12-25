"""Tests for the question filter that need no model: fake QA, generator and embedder."""

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from mcqgen.filtering import (
    ANSWER_LEAK,
    BAD_FORM,
    DUPLICATE,
    NOT_ANSWERABLE,
    TOO_SHORT,
    FilterConfig,
    QAPrediction,
    SentenceOutcome,
    best_span,
    cheap_rejection,
    filter_questions,
    generate_and_filter,
    normalise_answer,
    remove_duplicates,
    summarise,
    token_f1,
)
from mcqgen.qg import QGInput
from mcqgen.schemas import (
    AnswerSpan,
    FilterResult,
    GeneratedQuestion,
    RankedSentence,
    Sentence,
    SentenceAnswers,
)

ROOT = Path(__file__).resolve().parents[1]
SENTENCE_TEXT = "Photosynthesis converts light energy into chemical energy in the chloroplasts."


def sentence(text: str = SENTENCE_TEXT, position: int = 0) -> Sentence:
    return Sentence(
        text=text, section_index=0, page=1, block_index=position, position=position, keep=True
    )


def span(text: str, in_text: str = SENTENCE_TEXT) -> AnswerSpan:
    start = in_text.index(text)
    return AnswerSpan(text, start, start + len(text), "CONCEPT", "noun_chunk", 1.0)


def question(text: str, answer: str = "chloroplasts", window: str = SENTENCE_TEXT):
    return GeneratedQuestion(
        question=text,
        answer=span(answer, window),
        window=window,
        window_answer_start=window.index(answer),
        sentence=sentence(window),
    )


def qa_answering(answer: str | None, score: float = 0.9):
    """A fake QA function giving the same answer to every question, recording the calls."""
    calls: list[list[tuple[str, str]]] = []

    def qa(pairs: Sequence[tuple[str, str]]) -> list[QAPrediction]:
        calls.append(list(pairs))
        return [QAPrediction(answer, score) for _ in pairs]

    qa.calls = calls  # type: ignore[attr-defined]
    return qa


# --- Cheap checks ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Photosynthesis converts light energy into chemical energy?", BAD_FORM),
        ("The chloroplasts?", BAD_FORM),
        ("Where does photosynthesis happen in plants?", None),
        ("Photosynthesis happens where in the plant?", None),  # question word not first
        ("Does photosynthesis happen in the leaves?", None),
        ("Can light energy be converted?", None),
        ("Where is it?", TOO_SHORT),
        ("Is it?", TOO_SHORT),
        ("Where do the Chloroplasts convert light energy?", ANSWER_LEAK),
        ("Where does energy conversion in chloroplasts-like organelles happen?", ANSWER_LEAK),
        # Whole words only: "chloroplastsome" does not contain the answer.
        ("Where does the chloroplastsome convert energy?", None),
    ],
)
def test_cheap_checks(text: str, reason: str | None) -> None:
    assert cheap_rejection(question(text)) == reason


def test_bad_form_is_checked_before_too_short() -> None:
    assert cheap_rejection(question("Chloroplasts?")) == BAD_FORM


def test_too_short_is_checked_before_answer_leak() -> None:
    assert cheap_rejection(question("What are chloroplasts?")) == TOO_SHORT


def test_auxiliary_must_be_the_first_word() -> None:
    assert cheap_rejection(question("Light energy is converted into chemical energy?")) == BAD_FORM


def test_min_words_is_configurable() -> None:
    q = question("Where does photosynthesis happen?")
    assert cheap_rejection(q) is None
    assert cheap_rejection(q, FilterConfig(min_words=5)) == TOO_SHORT


# --- SQuAD normalisation and F1 --------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "normalised"),
    [
        ("The Predefined Rules.", "predefined rules"),
        ("  an   apple,  a pear ", "apple pear"),
        ("theory of the mind", "theory of mind"),
        ("U.S.-based", "usbased"),
        ("the", ""),
    ],
)
def test_normalise_answer(text: str, normalised: str) -> None:
    assert normalise_answer(text) == normalised


@pytest.mark.parametrize(
    ("prediction", "gold", "f1"),
    [
        ("the predefined rules", "predefined rules", 1.0),
        ("Predefined rules.", "predefined rules", 1.0),
        ("predefined rules and parameters", "predefined rules", 2 * 0.5 * 1.0 / 1.5),
        ("rules", "predefined rules", 2 * 1.0 * 0.5 / 1.5),
        ("light energy", "chloroplasts", 0.0),
        ("the", "a", 1.0),  # both empty after normalisation
        ("the", "chloroplasts", 0.0),
    ],
)
def test_token_f1(prediction: str, gold: str, f1: float) -> None:
    assert token_f1(prediction, gold) == pytest.approx(f1)


def test_token_f1_counts_repeated_tokens_once_each() -> None:
    # Common tokens: one "energy" only. Precision 1/3, recall 1/2.
    assert token_f1("energy energy light", "energy heat") == pytest.approx(0.4)


# --- QA span decoding ------------------------------------------------------------------------


def test_best_span_picks_the_context_span() -> None:
    #               null  q    sep  c1   c2   c3
    start = np.array([0.0, 9.0, 0.0, 1.0, 5.0, 0.0])
    end = np.array([0.0, 9.0, 0.0, 0.0, 1.0, 5.0])
    mask = np.array([0, 0, 0, 1, 1, 1])

    first, last, span_p, null_p = best_span(start, end, mask, max_answer_tokens=30)

    assert (first, last) == (4, 5)  # the question tokens are never part of the answer
    assert span_p > null_p


def test_best_span_respects_order_and_length() -> None:
    start = np.array([0.0, 0.0, 0.0, 5.0])
    end = np.array([0.0, 5.0, 0.0, 0.0])
    mask = np.array([0, 1, 1, 1])

    first, last, _, _ = best_span(start, end, mask, max_answer_tokens=30)
    assert first <= last
    first, last, _, _ = best_span(np.array([0, 5.0, 0, 0]), np.array([0, 0, 0, 5.0]), mask, 2)
    assert last - first < 2


def test_best_span_reports_a_strong_null() -> None:
    start = np.array([8.0, 0.0, 0.0, 0.0])
    end = np.array([8.0, 0.0, 0.0, 0.0])
    _, _, span_p, null_p = best_span(start, end, np.array([0, 0, 1, 1]), 30)
    assert null_p > span_p


# --- not_answerable --------------------------------------------------------------------------


GOOD = "Where does photosynthesis convert light energy?"


def test_not_answerable_when_qa_finds_no_answer() -> None:
    [result] = filter_questions([question(GOOD)], qa_answering(None, 0.8))

    assert (result.accepted, result.reason) == (False, NOT_ANSWERABLE)
    assert (result.qa_answer, result.qa_score, result.f1) == (None, 0.8, 0.0)


def test_not_answerable_when_qa_answers_something_else() -> None:
    [result] = filter_questions([question(GOOD)], qa_answering("light energy"))

    assert (result.accepted, result.reason, result.qa_answer) == (
        False,
        NOT_ANSWERABLE,
        "light energy",
    )
    assert result.f1 == 0.0


def test_accepted_when_qa_agrees_after_normalisation() -> None:
    [result] = filter_questions([question(GOOD)], qa_answering("the chloroplasts", 0.7))

    assert (result.accepted, result.reason) == (True, None)
    assert (result.qa_answer, result.qa_score, result.f1) == ("the chloroplasts", 0.7, 1.0)


def test_f1_threshold_is_configurable() -> None:
    # "chloroplasts of leaves" vs "chloroplasts": precision 1/3, recall 1, F1 0.5.
    qa = qa_answering("chloroplasts of leaves")
    [default] = filter_questions([question(GOOD)], qa)
    [strict] = filter_questions([question(GOOD)], qa, FilterConfig(min_f1=0.6))

    assert default.f1 == pytest.approx(0.5)
    assert default.accepted  # the threshold is inclusive
    assert strict.reason == NOT_ANSWERABLE


def test_qa_runs_once_and_only_on_questions_passing_the_cheap_checks() -> None:
    qa = qa_answering("chloroplasts")
    questions = [question(GOOD), question("Chloroplasts?"), question(GOOD.replace("Where", "How"))]

    results = filter_questions(questions, qa)

    assert [r.reason for r in results] == [None, BAD_FORM, None]
    assert qa.calls == [[(GOOD, SENTENCE_TEXT), (questions[2].question, SENTENCE_TEXT)]]
    assert results[1].qa_score is None and results[1].f1 is None


def test_no_qa_call_without_pending_questions() -> None:
    qa = qa_answering("chloroplasts")
    filter_questions([question("Chloroplasts?")], qa)
    assert qa.calls == [[]]


# --- Second chances --------------------------------------------------------------------------


TEXTS = [
    "Photosynthesis converts light energy into chemical energy in the chloroplasts.",
    "Mitochondria release energy through cellular respiration in animal cells.",
]
DOCUMENT = [sentence(text, position) for position, text in enumerate(TEXTS)]


def ranked(s: Sentence, rank: int, relevance: float = 0.5) -> RankedSentence:
    return RankedSentence(s, 0.0, 0.0, 0.0, 0.0, relevance, 0.0, rank)


def answers_for(s: Sentence, *texts: str, rank: int = 1) -> SentenceAnswers:
    [first, *rest] = [span(text, s.text) for text in texts]
    return SentenceAnswers(ranked(s, rank), first, rest)


class FakeGenerator:
    """Returns a scripted question per answer text and records every batch."""

    def __init__(self, questions: dict[str, str]) -> None:
        self.questions = questions
        self.batches: list[list[str]] = []

    def __call__(self, items: Sequence[QGInput]) -> list[GeneratedQuestion]:
        self.batches.append([item.answer.text for item in items])
        return [
            GeneratedQuestion(
                self.questions[item.answer.text],
                item.answer,
                item.window,
                item.answer_start,
                item.sentence,
            )
            for item in items
        ]


def qa_echoing_answers(answers: dict[str, str | None]):
    """A fake QA that answers each question with the scripted answer."""

    def qa(pairs: Sequence[tuple[str, str]]) -> list[QAPrediction]:
        return [QAPrediction(answers[q], 0.9) for q, _ in pairs]

    return qa


def test_second_chance_uses_the_alternatives_in_order() -> None:
    generate = FakeGenerator(
        {
            "chloroplasts": "Chloroplasts?",  # bad form
            "light energy": "What does photosynthesis convert into chemical energy?",
            "chemical energy": "What does photosynthesis turn light energy into?",
        }
    )
    qa = qa_echoing_answers(
        {
            "What does photosynthesis convert into chemical energy?": None,  # not answerable
            "What does photosynthesis turn light energy into?": "chemical energy",
        }
    )
    item = answers_for(DOCUMENT[0], "chloroplasts", "light energy", "chemical energy")

    [outcome] = generate_and_filter([item], DOCUMENT, generate, qa)

    assert [(r.attempt, r.reason) for r in outcome.attempts] == [
        (1, BAD_FORM),
        (2, NOT_ANSWERABLE),
        (3, None),
    ]
    assert outcome.kept is outcome.attempts[-1]
    assert outcome.kept.question.answer.text == "chemical energy"
    assert generate.batches == [["chloroplasts"], ["light energy"], ["chemical energy"]]


def test_second_chances_stop_at_the_first_accepted_and_are_batched() -> None:
    generate = FakeGenerator(
        {
            "chloroplasts": "Where does photosynthesis convert light energy?",
            "light energy": "unused",
            "cellular respiration": "Respiration?",
            "animal cells": "Where do mitochondria release energy through respiration?",
        }
    )
    qa = qa_echoing_answers(
        {
            "Where does photosynthesis convert light energy?": "chloroplasts",
            "Where do mitochondria release energy through respiration?": "in animal cells",
        }
    )
    items = [
        answers_for(DOCUMENT[0], "chloroplasts", "light energy"),
        answers_for(DOCUMENT[1], "cellular respiration", "animal cells"),
    ]

    first, second = generate_and_filter(items, DOCUMENT, generate, qa)

    assert [r.attempt for r in first.attempts] == [1]
    assert [r.attempt for r in second.attempts] == [1, 2] and second.kept is not None
    assert generate.batches == [["chloroplasts", "cellular respiration"], ["animal cells"]]


def test_all_attempts_rejected_and_sentence_without_answer() -> None:
    generate = FakeGenerator({"chloroplasts": "Chloroplasts?", "light energy": "Light?"})
    items = [
        answers_for(DOCUMENT[0], "chloroplasts", "light energy"),
        SentenceAnswers(ranked(DOCUMENT[1], 1), None, []),
    ]

    rejected, empty = generate_and_filter(items, DOCUMENT, generate, qa_answering(None))

    assert [(r.attempt, r.reason) for r in rejected.attempts] == [(1, BAD_FORM), (2, BAD_FORM)]
    assert rejected.kept is None
    assert empty.attempts == [] and empty.kept is None


def test_max_attempts_limits_second_chances() -> None:
    generate = FakeGenerator({"chloroplasts": "Chloroplasts?", "light energy": "Light?"})
    item = answers_for(DOCUMENT[0], "chloroplasts", "light energy")

    [outcome] = generate_and_filter(
        [item], DOCUMENT, generate, qa_answering(None), FilterConfig(max_attempts=1)
    )

    assert len(outcome.attempts) == 1


# --- Duplicates ------------------------------------------------------------------------------


def accepted_outcome(text: str, rank: int, relevance: float = 0.5, attempt: int = 1):
    s = sentence(SENTENCE_TEXT)
    result = FilterResult(question(text), accepted=True, attempt=attempt)
    attempts = [FilterResult(question("Q?"), False, BAD_FORM)] * (attempt - 1) + [result]
    return SentenceOutcome(
        SentenceAnswers(ranked(s, rank, relevance), span("chloroplasts")), attempts
    )


def fake_embedder(vectors: dict[str, list[float]]):
    def embed(texts: list[str]) -> np.ndarray:
        return np.array([vectors[text] for text in texts])

    return embed


def test_duplicate_of_the_higher_ranked_sentence_is_removed() -> None:
    low = accepted_outcome("A low-ranked question?", rank=3)
    high = accepted_outcome("A high-ranked question?", rank=1)
    other = accepted_outcome("Another question?", rank=2)
    embed = fake_embedder(
        {
            "A low-ranked question?": [1.0, 0.1, 0.0],
            "A high-ranked question?": [1.0, 0.0, 0.0],
            "Another question?": [0.0, 1.0, 0.0],
        }
    )

    removed = remove_duplicates([low, high, other], embed)

    assert removed == 1
    assert (low.final.accepted, low.final.reason) == (False, DUPLICATE)
    assert high.kept is not None and other.kept is not None


def test_equal_mmr_rank_is_broken_by_relevance() -> None:
    a = accepted_outcome("Question A?", rank=1, relevance=0.4)
    b = accepted_outcome("Question B?", rank=1, relevance=0.9)
    embed = fake_embedder({"Question A?": [1.0, 0.0], "Question B?": [2.0, 0.1]})  # unnormalised

    assert remove_duplicates([a, b], embed) == 1
    assert a.final.reason == DUPLICATE and b.kept is not None


def test_similarity_at_the_threshold_is_not_a_duplicate() -> None:
    a = accepted_outcome("Question A?", rank=1)
    b = accepted_outcome("Question B?", rank=2)
    angle = np.arccos(0.9)
    embed = fake_embedder(
        {"Question A?": [1.0, 0.0], "Question B?": [np.cos(angle), np.sin(angle) + 1e-6]}
    )

    assert remove_duplicates([a, b], embed) == 0


def test_rejected_questions_are_not_compared() -> None:
    rejected = SentenceOutcome(
        SentenceAnswers(ranked(sentence(), 1), span("chloroplasts")),
        [FilterResult(question("Same question?"), False, NOT_ANSWERABLE)],
    )
    kept = accepted_outcome("Same question?", rank=2)

    def embed(texts: list[str]) -> np.ndarray:
        raise AssertionError("no embedding needed for a single kept question")

    assert remove_duplicates([rejected, kept], embed) == 0
    assert kept.kept is not None


# --- Summary ---------------------------------------------------------------------------------


def test_summary_counts() -> None:
    first = accepted_outcome("First?", rank=1)
    recovered = accepted_outcome("Recovered?", rank=2, attempt=2)
    duplicate = accepted_outcome("Duplicate?", rank=3)
    duplicate.attempts[-1] = FilterResult(question("Duplicate?"), False, DUPLICATE)
    failed = SentenceOutcome(
        SentenceAnswers(ranked(sentence(), 4), span("chloroplasts")),
        [
            FilterResult(question("Q?"), False, ANSWER_LEAK, attempt=1),
            FilterResult(question("Q?"), False, TOO_SHORT, attempt=2),
        ],
    )
    empty = SentenceOutcome(SentenceAnswers(ranked(sentence(), 5), None))

    summary = summarise([first, recovered, duplicate, failed, empty])

    assert summary.questions == 4
    assert summary.accepted_first == 2  # "Duplicate?" passed the checks at its first attempt
    assert summary.recovered == 1
    assert summary.rejected_first == {
        BAD_FORM: 1,
        TOO_SHORT: 0,
        ANSWER_LEAK: 1,
        NOT_ANSWERABLE: 0,
    }
    assert summary.duplicates == 1
    assert summary.final == 2


def test_importing_filtering_does_not_import_transformers() -> None:
    code = (
        "import sys, mcqgen.filtering; print('transformers' in sys.modules, 'torch' in sys.modules)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT
    )
    assert result.stdout.split() == ["False", "False"]

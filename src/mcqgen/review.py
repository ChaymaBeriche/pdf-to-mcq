"""Helping a teacher review a quiz: why each question was chosen, in plain words, which
questions to check, and editing a question.

Everything here is pure (no Streamlit, no model) and works on finished MCQs and their
``MCQExplanation``; the thresholds are ``ReviewConfig``, the ``[review]`` table of
configs/pipeline.toml.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from mcqgen.filtering import normalise_answer
from mcqgen.schemas import MCQ, Distractor, MCQExplanation, Quiz

AMBIGUOUS = "ambiguous"
LOW_CONFIDENCE = "low_confidence"

# needs_review reason -> what it means, for the teacher.
REVIEW_REASONS = {
    AMBIGUOUS: (
        "The second model's answer is our answer plus more: the question may have "
        "another right answer."
    ),
    LOW_CONFIDENCE: "The second model was not sure of its answer to this question.",
}

# An edited question always has exactly this many wrong options.
N_DISTRACTORS = 3
EDITED = "edited"  # Distractor.source and AnswerSpan.source of text a person typed


@dataclass(frozen=True)
class ReviewConfig:
    """Thresholds of the plain-language explanation and of the review badges.

    Attributes:
        high_tfidf: normalised TF-IDF (``MCQExplanation.tfidf_norm``, 0 to 1 within the
            section) from which a sentence "contains key terms of the document".
        high_centrality: normalised centrality (``centrality_norm``) from which a sentence
            is "close to the document's main topic".
        full_match_f1: token F1 between the QA model's answer and ours from which the two
            are the same answer (1 is an exact match after SQuAD normalisation).
        low_confidence: QA confidence below which a question is flagged ``low_confidence``
            and a matching answer is reported as found "with low confidence" rather than
            "confirmed by a second model" (one threshold, so text and badge agree).
    """

    high_tfidf: float = 0.6
    high_centrality: float = 0.6
    full_match_f1: float = 1.0
    low_confidence: float = 0.3

    def __post_init__(self) -> None:
        for name in (
            "high_tfidf",
            "high_centrality",
            "full_match_f1",
            "low_confidence",
        ):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")


# --- Comparing the QA model's answer with ours -------------------------------------------------


def _tokens(text: str | None) -> list[str]:
    return normalise_answer(text or "").split()


def _find(tokens: Sequence[str], part: Sequence[str]) -> int:
    """Index of the first occurrence of ``part`` in ``tokens`` as a run, or -1."""
    if not part:
        return -1
    for i in range(len(tokens) - len(part) + 1):
        if list(tokens[i : i + len(part)]) == list(part):
            return i
    return -1


def qa_inside_ours(mcq: MCQ) -> bool:
    """The QA model's answer is shorter than ours and part of it ("ACT" for "ACT dataset")."""
    e = mcq.explanation
    qa, ours = _tokens(e.qa_answer if e else None), _tokens(mcq.answer.text)
    return 0 < len(qa) < len(ours) and _find(ours, qa) >= 0


def ours_inside_qa_with_more(mcq: MCQ) -> bool:
    """The QA model's answer holds ours plus other content words (not only stop words)."""
    e = mcq.explanation
    qa, ours = _tokens(e.qa_answer if e else None), _tokens(mcq.answer.text)
    start = _find(qa, ours)
    if start < 0 or len(qa) == len(ours):
        return False
    rest = qa[:start] + qa[start + len(ours) :]
    return any(word not in ENGLISH_STOP_WORDS for word in rest)


def _full_match(e: MCQExplanation, config: ReviewConfig) -> bool:
    return e.f1 is not None and e.f1 >= config.full_match_f1 - 1e-9


# --- Plain-language explanation ----------------------------------------------------------------


def _ranking_sentence(e: MCQExplanation, config: ReviewConfig) -> str:
    key_terms = e.tfidf_norm >= config.high_tfidf
    central = e.centrality_norm >= config.high_centrality
    if key_terms and central:
        return (
            "Chosen because it contains key terms of the document and is close to its main topic."
        )
    if key_terms:
        return "Chosen because it contains key terms of the document."
    if central:
        return "Chosen because it is close to the document's main topic."
    return "Chosen as one of the most relevant sentences in its part of the document."


# Verification outcome -> (sentence on its own, ending after "a second-choice answer ...,").
_VERIFICATION = {
    "confirmed": ("The answer was confirmed by a second model.", "which a second model confirmed."),
    "unsure": (
        "A second model found the same answer, but with low confidence.",
        "which a second model found with low confidence.",
    ),
    "partial": (
        "A second model's answer only partly matches it.",
        "which a second model's answer only partly matches.",
    ),
}


def _verification(mcq: MCQ, config: ReviewConfig) -> str | None:
    e = mcq.explanation
    if e is None or e.qa_answer is None or e.f1 is None:
        return None
    if _full_match(e, config) or qa_inside_ours(mcq):
        confident = e.qa_score is not None and e.qa_score >= config.low_confidence
        return "confirmed" if confident else "unsure"
    return "partial"


def plain_explanation(mcq: MCQ, config: ReviewConfig | None = None) -> str:
    """Why the MCQ was chosen, in 1 to 3 short sentences for a teacher; "" without an
    explanation.

    1. Ranking: "contains key terms of the document" (normalised TF-IDF of at least
       ``high_tfidf``) and/or "close to the document's main topic" (normalised centrality
       of at least ``high_centrality``).
    2. Verification: "confirmed by a second model" when the QA model gave the same answer
       (F1 of at least ``full_match_f1``) or a shorter part of it, with a confidence of at
       least ``low_confidence``. An answer recovered on a later attempt is "built
       from a second-choice answer in the sentence", in the same sentence.
    3. "The sentence refers to something mentioned just before it" for a pronoun subject.
    """
    e = mcq.explanation
    if e is None:
        return ""
    config = config or ReviewConfig()
    sentences = [_ranking_sentence(e, config)]
    outcome = _verification(mcq, config)
    if e.attempt > 1:
        second_choice = "It was built from a second-choice answer in the sentence"
        if outcome is None:
            sentences.append(second_choice + ".")
        else:
            sentences.append(f"{second_choice}, {_VERIFICATION[outcome][1]}")
    elif outcome is not None:
        sentences.append(_VERIFICATION[outcome][0])
    if "pronoun_subject" in e.flags:
        sentences.append("The sentence refers to something mentioned just before it.")
    return " ".join(sentences)


# --- Questions to check ------------------------------------------------------------------------


def needs_review(mcq: MCQ, config: ReviewConfig | None = None) -> list[str]:
    """Why a teacher should check the MCQ (``REVIEW_REASONS`` keys), or [] when nothing.

    - ``ambiguous``: the QA model's answer holds ours plus other content words, so the
      question may have another right answer. A QA answer shorter than ours and part of it
      is not flagged.
    - ``low_confidence``: the QA model's confidence is below ``low_confidence``.

    An MCQ a person edited is never flagged: they have checked it.
    """
    e = mcq.explanation
    if e is None or mcq.edited:
        return []
    config = config or ReviewConfig()
    reasons = []
    if ours_inside_qa_with_more(mcq):
        reasons.append(AMBIGUOUS)
    if e.qa_score is not None and e.qa_score < config.low_confidence:
        reasons.append(LOW_CONFIDENCE)
    return reasons


# --- Editing -----------------------------------------------------------------------------------


def _clean(text: str) -> str:
    return " ".join(text.split())


@dataclass(frozen=True)
class Edit:
    """A question, its correct answer and its wrong options, as a person typed them."""

    question: str
    answer: str
    distractors: tuple[str, ...]

    @classmethod
    def of(cls, mcq: MCQ) -> "Edit":
        """The MCQ's current text; missing wrong options are empty."""
        wrong = [d.text for d in mcq.distractors][:N_DISTRACTORS]
        wrong += [""] * (N_DISTRACTORS - len(wrong))
        return cls(mcq.question, mcq.answer.text, tuple(wrong))

    def cleaned(self) -> "Edit":
        """Whitespace trimmed and collapsed in every field."""
        return Edit(
            _clean(self.question), _clean(self.answer), tuple(_clean(d) for d in self.distractors)
        )


def validate_edit(edit: Edit) -> list[str]:
    """What is wrong with an edit, in words for the person; [] when it can be saved.

    Every field must be filled, the question must end with "?" and the answer and the
    ``N_DISTRACTORS`` wrong options must be distinct, ignoring case.
    """
    edit = edit.cleaned()
    errors = []
    if not edit.question:
        errors.append("The question is empty.")
    elif not edit.question.endswith("?"):
        errors.append('The question must end with "?".')
    if not edit.answer:
        errors.append("The correct answer is empty.")
    if len(edit.distractors) != N_DISTRACTORS:
        errors.append(f"There must be {N_DISTRACTORS} wrong options.")
    for number, text in enumerate(edit.distractors, 1):
        if not text:
            errors.append(f"Wrong option {number} is empty.")
    options = [edit.answer, *edit.distractors]
    if all(options) and len({o.casefold() for o in options}) < len(options):
        errors.append("The 4 options must all be different (ignoring upper and lower case).")
    return errors


def apply_edit(mcq: MCQ, edit: Edit) -> MCQ:
    """The MCQ with the edit's text, marked ``edited``; the edit must be valid.

    The correct answer keeps its position among the options and the wrong options fill the
    others in order. An answer or wrong option whose text changed gets the source
    "edited"; a changed answer's offsets point to its first occurrence in the source
    sentence, or are -1 when the sentence does not contain it. Unchanged wrong options
    keep their similarity; a changed one has similarity 0 (not computed).
    """
    edit = edit.cleaned()
    n_options = 1 + len(edit.distractors)
    correct = mcq.correct_index if mcq.correct_index < n_options else 0
    wrong = iter(edit.distractors)
    options = [edit.answer if i == correct else next(wrong) for i in range(n_options)]

    answer = mcq.answer
    if edit.answer != answer.text:
        start = mcq.sentence.find(edit.answer)
        end = start + len(edit.answer) if start >= 0 else -1
        answer = replace(answer, text=edit.answer, start=start, end=end, source=EDITED)
    by_text = {d.text: d for d in mcq.distractors}
    distractors = [by_text.get(text) or Distractor(text, 0.0, EDITED) for text in edit.distractors]
    return replace(
        mcq,
        question=edit.question,
        answer=answer,
        distractors=distractors,
        options=options,
        correct_index=correct,
        edited=True,
    )


def apply_edits(quiz: Quiz, edits: Mapping[int, Edit]) -> Quiz:
    """The quiz with each MCQ whose index has an edit replaced by its edited version."""
    mcqs = [apply_edit(m, edits[i]) if i in edits else m for i, m in enumerate(quiz.mcqs)]
    return replace(quiz, mcqs=mcqs)

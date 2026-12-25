"""Reject generated questions that are malformed, give their answer away or cannot be answered.

Checks, cheapest first; a question's reason is the first one it fails:

1. ``bad_form``: no question word (what, who, ...) and no leading auxiliary or modal verb
   ("Is...", "Can...").
2. ``too_short``: fewer than ``FilterConfig.min_words`` words.
3. ``answer_leak``: the answer text appears in the question (whole words, case ignored).
4. ``not_answerable``: an extractive QA model trained on SQuAD 2.0 reads the question and
   the window the question was generated from. The question is rejected when the model
   predicts "no answer", or when its answer and ours overlap too little (SQuAD token F1
   below ``FilterConfig.min_f1``): the question asks for something else.

Second chances (``generate_and_filter``): a sentence whose question is rejected gets a new
question for its first alternative answer, then its second, each filtered again.

Duplicates (``remove_duplicates``): of two accepted questions whose embeddings are closer
than ``FilterConfig.duplicate_threshold`` (cosine), the one from the lower-ranked sentence
is rejected as ``duplicate``.

``transformers`` and ``torch`` are imported only when the QA model is first used.
"""

import os
import re
import string
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from mcqgen.qg import QGInput, build_input
from mcqgen.schemas import AnswerSpan, FilterResult, GeneratedQuestion, Sentence, SentenceAnswers

if TYPE_CHECKING:
    from mcqgen.ranking import Encoder

QA_MODEL = "deepset/roberta-base-squad2"

# Reasons on FilterResult.reason.
BAD_FORM = "bad_form"
TOO_SHORT = "too_short"
ANSWER_LEAK = "answer_leak"
NOT_ANSWERABLE = "not_answerable"
DUPLICATE = "duplicate"
REASONS = (BAD_FORM, TOO_SHORT, ANSWER_LEAK, NOT_ANSWERABLE, DUPLICATE)

QUESTION_WORDS = frozenset({"what", "who", "whom", "whose", "when", "where", "which", "why", "how"})
AUXILIARIES = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "should",
        "has",
        "have",
        "had",
    }
)

_WORD = re.compile(r"\w+(?:['’-]\w+)*")


@dataclass(frozen=True)
class FilterConfig:
    """Attributes:
    min_words: a question has at least this many words.
    min_f1: the QA model's answer must reach this SQuAD token F1 against ours.
    duplicate_threshold: two accepted questions whose embeddings have a cosine similarity
        above this are duplicates.
    max_attempts: questions tried per sentence: its answer, then its alternatives.
    """

    min_words: int = 4
    min_f1: float = 0.5
    duplicate_threshold: float = 0.9
    max_attempts: int = 3


# --- Cheap checks ----------------------------------------------------------------------------


def words(text: str) -> list[str]:
    """The words of a text, lowercased; "don't" and "sub-task" are one word each."""
    return _WORD.findall(text.lower())


def has_question_form(question: str) -> bool:
    """It contains a question word, or starts with an auxiliary or modal verb."""
    found = words(question)
    return bool(found) and (found[0] in AUXILIARIES or any(w in QUESTION_WORDS for w in found))


def leaks_answer(question: str, answer: str) -> bool:
    """The answer text appears in the question as whole words, case ignored."""
    pattern = rf"(?<!\w){re.escape(answer.strip())}(?!\w)"
    return re.search(pattern, question, re.IGNORECASE) is not None


def cheap_rejection(question: GeneratedQuestion, config: FilterConfig | None = None) -> str | None:
    """The first cheap check the question fails, or None when it passes them all."""
    config = config or FilterConfig()
    if not has_question_form(question.question):
        return BAD_FORM
    if len(words(question.question)) < config.min_words:
        return TOO_SHORT
    if leaks_answer(question.question, question.answer.text):
        return ANSWER_LEAK
    return None


# --- SQuAD answer comparison -----------------------------------------------------------------

_PUNCTUATION = frozenset(string.punctuation)
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalise_answer(text: str) -> str:
    """The official SQuAD normalisation: lowercase, drop punctuation and articles, collapse
    whitespace."""
    text = "".join(char for char in text.lower() if char not in _PUNCTUATION)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def token_f1(prediction: str, gold: str) -> float:
    """The official SQuAD token F1 of two answers, after ``normalise_answer``.

    As in the SQuAD 2.0 evaluation, when either is empty after normalisation the F1 is 1
    if both are, else 0.
    """
    predicted = normalise_answer(prediction).split()
    expected = normalise_answer(gold).split()
    if not predicted or not expected:
        return float(predicted == expected)
    same = sum((Counter(predicted) & Counter(expected)).values())
    if same == 0:
        return 0.0
    precision = same / len(predicted)
    recall = same / len(expected)
    return 2 * precision * recall / (precision + recall)


# --- QA model --------------------------------------------------------------------------------


@dataclass(frozen=True)
class QAPrediction:
    """What the QA model answered: a span of the context, or None for "no answer".

    ``score`` is the model's probability for that prediction.
    """

    answer: str | None
    score: float


# Answers a batch of (question, context) pairs, one prediction per pair.
QAFunction = Callable[[Sequence[tuple[str, str]]], list[QAPrediction]]


def _softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def best_span(
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    context_mask: np.ndarray,
    max_answer_tokens: int,
) -> tuple[int, int, float, float]:
    """The most probable answer span of one input, and the probability of "no answer".

    Logits are per token, the first token being the null answer (SQuAD 2.0's [CLS]); start
    and end are softmaxed over the context tokens and the null token, as the Hugging Face
    QA pipeline does. Returns ``(start, end, span_probability, null_probability)`` with
    ``end`` inclusive; a span lies in the context, ends at or after its start and has at
    most ``max_answer_tokens`` tokens. ``(0, 0, 0.0, null)`` when the context is empty.
    """
    allowed = context_mask.astype(bool).copy()
    allowed[0] = True
    p_start = _softmax(np.where(allowed, start_logits, -np.inf))
    p_end = _softmax(np.where(allowed, end_logits, -np.inf))
    null = float(p_start[0] * p_end[0])
    context = np.flatnonzero(context_mask)
    if context.size == 0:
        return 0, 0, 0.0, null
    scores = np.outer(p_start[context], p_end[context])
    positions = context[:, None], context[None, :]
    valid = (positions[1] >= positions[0]) & (positions[1] - positions[0] < max_answer_tokens)
    scores = np.where(valid, scores, 0.0)
    i, j = np.unravel_index(int(scores.argmax()), scores.shape)
    return int(context[i]), int(context[j]), float(scores[i, j]), null


class QAModel:
    """The extractive QA model, loaded from the local cache on first use, on CUDA if any.

    Call ``answer`` (or the instance) with (question, context) pairs. Contexts longer than
    ``max_length`` tokens with their question are truncated: windows are three sentences.
    """

    def __init__(
        self,
        model_name: str = QA_MODEL,
        batch_size: int = 32,
        max_length: int = 512,
        max_answer_tokens: int = 30,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.max_answer_tokens = max_answer_tokens
        self.device = "not loaded"
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForQuestionAnswering.from_pretrained(self.model_name)
        self._model = model.to(self.device).eval()

    def _answer_batch(self, pairs: Sequence[tuple[str, str]]) -> list[QAPrediction]:
        import torch

        assert self._model is not None and self._tokenizer is not None
        encoded = self._tokenizer(
            [question for question, _ in pairs],
            [context for _, context in pairs],
            truncation="only_second",
            max_length=self.max_length,
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = encoded.pop("offset_mapping").tolist()
        with torch.inference_mode():
            output = self._model(**encoded.to(self.device))
        starts = output.start_logits.float().cpu().numpy()
        ends = output.end_logits.float().cpu().numpy()
        predictions = []
        for i, (_, context) in enumerate(pairs):
            mask = np.array([sid == 1 for sid in encoded.sequence_ids(i)])
            start, end, span_p, null_p = best_span(starts[i], ends[i], mask, self.max_answer_tokens)
            if null_p >= span_p:
                predictions.append(QAPrediction(None, null_p))
            else:
                text = context[offsets[i][start][0] : offsets[i][end][1]].strip()
                predictions.append(QAPrediction(text, span_p))
        return predictions

    def answer(self, pairs: Sequence[tuple[str, str]]) -> list[QAPrediction]:
        """One prediction per (question, context) pair, in batches of ``batch_size``."""
        if not pairs:
            return []
        if self._model is None:
            self._load()
        predictions: list[QAPrediction] = []
        for i in range(0, len(pairs), self.batch_size):
            predictions += self._answer_batch(pairs[i : i + self.batch_size])
        return predictions

    __call__ = answer


# --- Filtering -------------------------------------------------------------------------------


def filter_questions(
    questions: Sequence[GeneratedQuestion],
    qa: QAFunction,
    config: FilterConfig | None = None,
    attempt: int = 1,
) -> list[FilterResult]:
    """One verdict per question, in order; the QA model runs once, on the questions that
    passed the cheap checks."""
    config = config or FilterConfig()
    results = [
        FilterResult(q, accepted=False, reason=reason, attempt=attempt)
        if (reason := cheap_rejection(q, config))
        else None
        for q in questions
    ]
    pending = [i for i, result in enumerate(results) if result is None]
    predictions = qa([(questions[i].question, questions[i].window) for i in pending])
    if len(predictions) != len(pending):
        raise ValueError(f"{len(predictions)} QA predictions for {len(pending)} questions")
    for i, prediction in zip(pending, predictions, strict=True):
        question = questions[i]
        f1 = (
            token_f1(prediction.answer, question.answer.text)
            if prediction.answer is not None
            else 0.0
        )
        accepted = prediction.answer is not None and f1 >= config.min_f1
        results[i] = FilterResult(
            question,
            accepted=accepted,
            reason=None if accepted else NOT_ANSWERABLE,
            qa_answer=prediction.answer,
            qa_score=prediction.score,
            f1=f1,
            attempt=attempt,
        )
    return [result for result in results if result is not None]


# Generates one question per input, in order (QuestionGenerator.generate).
QuestionMaker = Callable[[Sequence[QGInput]], list[GeneratedQuestion]]


@dataclass
class SentenceOutcome:
    """Every question tried for a selected sentence, in order.

    ``attempts`` ends at the first accepted question, or holds one rejected question per
    answer tried. ``remove_duplicates`` may turn the accepted one into a ``duplicate``.
    """

    answers: SentenceAnswers
    attempts: list[FilterResult] = field(default_factory=list)

    @property
    def final(self) -> FilterResult | None:
        return self.attempts[-1] if self.attempts else None

    @property
    def kept(self) -> FilterResult | None:
        """The accepted question, or None."""
        final = self.final
        return final if final is not None and final.accepted else None


def _answers_to_try(answers: SentenceAnswers, max_attempts: int) -> list[AnswerSpan]:
    if answers.answer is None:
        return []
    return [answers.answer, *answers.alternatives][:max_attempts]


def generate_and_filter(
    answers: Sequence[SentenceAnswers],
    sentences: Sequence[Sentence],
    generate: QuestionMaker,
    qa: QAFunction,
    config: FilterConfig | None = None,
) -> list[SentenceOutcome]:
    """Generate and filter a question per sentence, with second chances; one outcome per
    sentence, in order.

    Attempt ``k`` generates, in one batch, the questions of every sentence whose earlier
    attempts were all rejected, for its ``k``-th answer (chosen, then alternatives), and
    filters them in one batch. A sentence without answer gets no attempt. ``sentences`` is
    the whole document's, as ``qg.build_input`` needs. Duplicates are not removed here.
    """
    config = config or FilterConfig()
    outcomes = [SentenceOutcome(item) for item in answers]
    to_try = [_answers_to_try(item, config.max_attempts) for item in answers]
    for attempt in range(1, config.max_attempts + 1):
        waiting = [
            i
            for i, outcome in enumerate(outcomes)
            if outcome.kept is None and len(to_try[i]) >= attempt
        ]
        if not waiting:
            break
        inputs = [
            build_input(answers[i].ranked.sentence, to_try[i][attempt - 1], sentences)
            for i in waiting
        ]
        questions = generate(inputs)
        results = filter_questions(questions, qa, config, attempt=attempt)
        for i, result in zip(waiting, results, strict=True):
            outcomes[i].attempts.append(result)
    return outcomes


def rank_key(answers: SentenceAnswers) -> tuple[int, float]:
    """Sort key of a sentence's rank, best first: MMR rank within its section, then
    relevance."""
    return answers.ranked.mmr_rank, -answers.ranked.relevance


def remove_duplicates(
    outcomes: Sequence[SentenceOutcome],
    embed: "Encoder | None" = None,
    config: FilterConfig | None = None,
) -> int:
    """Reject as ``duplicate`` each kept question too similar to one of a better-ranked
    sentence; returns how many were rejected.

    Kept questions are visited best-ranked first (``rank_key``); one whose question embedding
    has a cosine similarity above ``duplicate_threshold`` with an already kept question is
    rejected. ``embed`` defaults to the MiniLM encoder of ranking. Changes ``outcomes``.
    """
    config = config or FilterConfig()
    kept = sorted((o for o in outcomes if o.kept is not None), key=lambda o: rank_key(o.answers))
    if len(kept) < 2:
        return 0
    if embed is None:
        from mcqgen.ranking import encode as embed
    vectors = np.asarray(embed([o.kept.question.question for o in kept]), dtype=float)
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    chosen: list[int] = []
    removed = 0
    for i, outcome in enumerate(kept):
        if chosen and float((vectors[chosen] @ vectors[i]).max()) > config.duplicate_threshold:
            outcome.attempts[-1] = replace(outcome.attempts[-1], accepted=False, reason=DUPLICATE)
            removed += 1
        else:
            chosen.append(i)
    return removed


@dataclass
class FilterSummary:
    """Counts for one document.

    ``questions == accepted_first + sum(rejected_first.values())``: ``rejected_first``
    counts first-attempt rejections by reason. ``recovered`` sentences had a later attempt
    accepted; ``final == accepted_first + recovered - duplicates``.
    """

    questions: int = 0
    accepted_first: int = 0
    recovered: int = 0
    rejected_first: dict[str, int] = field(default_factory=dict)
    duplicates: int = 0
    final: int = 0


def summarise(outcomes: Sequence[SentenceOutcome]) -> FilterSummary:
    """Count what the filter did to a document's questions."""
    summary = FilterSummary(rejected_first={reason: 0 for reason in REASONS[:-1]})
    for outcome in outcomes:
        if not outcome.attempts:
            continue
        first, final = outcome.attempts[0], outcome.attempts[-1]
        summary.questions += 1
        passed = final.accepted or final.reason == DUPLICATE
        if len(outcome.attempts) == 1 and passed:
            summary.accepted_first += 1
        else:
            summary.rejected_first[first.reason] += 1
            summary.recovered += passed
        summary.duplicates += final.reason == DUPLICATE
        summary.final += final.accepted
    return summary

"""Choose three wrong options for each accepted question and assemble the MCQ.

Candidates are the other entries of the document's answer pool with the answer's type
(``answers.other_entries``). Each candidate goes through safety filters, first failure
recorded:

1. ``lemma_overlap``: more than half of the candidate's content lemmas are the answer's, or
   the other way round (``answers.shares_most_lemmas``): "predefined rules" for the answer
   "rules" would be a second right answer.
2. ``synonym``: it shares a WordNet synset with the answer.
3. ``acronym``: one is the acronym of the other ("CNN", "convolutional neural network";
   "L-OCR task", "LATEX Optical Character Recognition"): see ``is_acronym``.
4. ``same_head``: both have the same head noun ("striking difference", "significant
   difference"), unless it is a generic noun ("task", "model"... ``answers.GENERIC_NOUNS``):
   the option would only differ by a modifier, and may well be right too.
5. ``in_question``: it appears in the question (whole words, case ignored).
6. ``length_mismatch``: its word count is too far from the answer's: an option much longer
   or shorter than the others stands out.
7. ``not_word_like``: it has no content lemma ("ones"), or too few of its alphabetic words
   are known words (``segmentation.known_word_checker``: a spaCy vector, WordNet, or used
   often enough in the document): "εls", "yLS". Numeric answers skip this check.

Then the similarity band: the candidate's MiniLM cosine similarity to the answer must be in
``[min_similarity, max_similarity]`` (``too_dissimilar`` / ``too_similar``): too far is an
obviously wrong option, too close is a paraphrase of the answer. Among the candidates left,
MMR picks the distractors: relevance is the similarity to the answer, minus a penalty for
the similarity to the distractors already picked, so two near-identical options are not
both chosen (the others are ``not_selected``).

Numeric answers (``NUMERIC_TYPES``) that are short of distractors after the pool get nearby
values in the answer's format (``numeric_variants``). A question still short of distractors
is dropped as ``insufficient_distractors``.
"""

import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from mcqgen.answers import GENERIC_NOUNS, other_entries, shares_most_lemmas
from mcqgen.filtering import leaks_answer, words
from mcqgen.schemas import MCQ, Distractor, FilterResult
from mcqgen.segmentation import SegmentationConfig

if TYPE_CHECKING:
    from mcqgen.ranking import Encoder

NUMERIC_TYPES = frozenset({"CARDINAL", "PERCENT", "QUANTITY", "MONEY", "DATE"})

# Reasons on CandidateVerdict.reason.
LEMMA_OVERLAP = "lemma_overlap"
SYNONYM = "synonym"
ACRONYM = "acronym"
SAME_HEAD = "same_head"
IN_QUESTION = "in_question"
LENGTH_MISMATCH = "length_mismatch"
NOT_WORD_LIKE = "not_word_like"
TOO_DISSIMILAR = "too_dissimilar"
TOO_SIMILAR = "too_similar"
NOT_SELECTED = "not_selected"
# Reason on DistractorOutcome.reason.
INSUFFICIENT_DISTRACTORS = "insufficient_distractors"

POOL = "pool"
GENERATED = "generated"

# WordNet synset names of a text.
SynsetLookup = Callable[[str], set[str]]
# Whether a word is a known word (segmentation.known_word_checker).
WordCheck = Callable[[str], bool]


@dataclass(frozen=True)
class TextInfo:
    """What the safety filters need from the parse of an option text.

    Attributes:
        lemmas: lowercased content lemmas (``ranking.content_lemma``).
        content_words: the content words as written, in order (their initials make an
            acronym).
        head: lowercased lemma of the root of the parse, None for an empty text.
        alpha_words: the alphabetic words, for the known-word check.
    """

    lemmas: frozenset[str]
    content_words: tuple[str, ...]
    head: str | None
    alpha_words: tuple[str, ...]


# Parses texts, one TextInfo per text.
Analyser = Callable[[list[str]], list[TextInfo]]


@dataclass(frozen=True)
class DistractorConfig:
    """Attributes:
    count: distractors per question.
    max_word_gap: a candidate's word count differs from the answer's by at most this...
    max_word_ratio: ...and the longer of the two has at most this many times the words of
        the shorter.
    min_similarity: lower end of the similarity band (cosine to the answer).
    max_similarity: upper end of the similarity band. Tuned on the three samples, where
        MiniLM similarities of short phrases are low (median 0.15-0.26, best candidates
        0.3-0.6): above 0.65 were mostly paraphrases or near-answers ("alphanumeric
        strings" for "Alpha-Numeric Tokens", "data" for "datasets", "dimensions" for
        "dimensionality"), and lowering the bound from 0.85 to 0.65 lost no MCQ; raising
        the lower bound to 0.3 lost one, to 0.35 a third of them.
    mmr_lambda: ``lambda * similarity_to_answer - (1 - lambda) * max_similarity_to_chosen``.
    seed: options are shuffled with a seed made of this, the question and the answer.
    min_known_share: among a candidate's alphabetic words, the share of known words must
        reach this; segmentation's threshold for sentences.
    """

    count: int = 3
    max_word_gap: int = 2
    max_word_ratio: float = 2.0
    min_similarity: float = 0.25
    max_similarity: float = 0.65
    mmr_lambda: float = 0.7
    seed: int = 0
    min_known_share: float = SegmentationConfig().min_known_share


@dataclass
class CandidateVerdict:
    """What happened to one pool candidate: ``reason`` is None when it was chosen.

    ``similarity`` is its cosine similarity to the answer, None when a safety filter
    rejected it before embedding.
    """

    text: str
    reason: str | None
    similarity: float | None = None


@dataclass
class DistractorOutcome:
    """The distractor stage's result for one accepted question.

    ``mcq`` is None when the question was dropped, ``reason`` then saying why.
    """

    result: FilterResult
    mcq: MCQ | None
    reason: str | None = None
    candidates: list[CandidateVerdict] = field(default_factory=list)


# --- Default analyser, known words, WordNet and embedder -------------------------------------


def spacy_analysis(texts: list[str]) -> list[TextInfo]:
    """Parse each text with the project's spaCy pipeline.

    Content lemmas are ``ranking.content_lemma``'s, without those that are stop words
    themselves: "ones" is not a stop word, but its lemma "one" is.
    """
    from mcqgen.ranking import content_lemma
    from mcqgen.segmentation import load_nlp

    nlp = load_nlp()
    infos = []
    for doc in nlp.pipe(texts):
        content = [
            (token, lemma)
            for token in doc
            if (lemma := content_lemma(token)) and lemma not in nlp.Defaults.stop_words
        ]
        infos.append(
            TextInfo(
                lemmas=frozenset(lemma for _, lemma in content),
                content_words=tuple(token.text for token, _ in content),
                head=doc[:].root.lemma_.lower() if len(doc) else None,
                alpha_words=tuple(token.text for token in doc if token.is_alpha),
            )
        )
    return infos


def document_word_check(word_counts: Mapping[str, int] | None = None) -> WordCheck:
    """Segmentation's known-word check with the spaCy vocabulary and the document's word
    counts (``Document.word_counts``; none given, only vectors and WordNet count)."""
    from mcqgen.segmentation import known_word_checker, load_nlp

    return known_word_checker(
        load_nlp().vocab, word_counts or {}, SegmentationConfig().min_document_count
    )


@lru_cache(maxsize=4096)
def _wordnet_synsets(phrase: str) -> frozenset[str]:
    from nltk.corpus import wordnet

    return frozenset(synset.name() for synset in wordnet.synsets(phrase))


def wordnet_synsets(text: str) -> set[str]:
    """WordNet synsets of the whole text as one lemma ("neural network" ->
    neural_network.n.01...); empty for phrases WordNet does not know."""
    phrase = "_".join(text.lower().split())
    return set(_wordnet_synsets(phrase)) if phrase else set()


# --- Safety filters --------------------------------------------------------------------------


def length_mismatch(candidate: str, answer: str, config: DistractorConfig) -> bool:
    """The word counts differ by more than ``max_word_gap`` or more than ``max_word_ratio``
    times."""
    a, b = len(words(candidate)), len(words(answer))
    if min(a, b) == 0:
        return a != b
    return abs(a - b) > config.max_word_gap or max(a, b) > config.max_word_ratio * min(a, b)


_ACRONYM_JOINERS = re.compile(r"[\s.\-‐]+")


def _without_generic_tail(text: str) -> str:
    """The text without a final generic noun, singular or plural: "L-OCR task" -> "L-OCR"."""
    parts = text.split()
    last = parts[-1].lower() if parts else ""
    if len(parts) > 1 and (last in GENERIC_NOUNS or last.removesuffix("s") in GENERIC_NOUNS):
        return " ".join(parts[:-1])
    return text


def is_acronym(short: str, long_content_words: Sequence[str]) -> bool:
    """``short`` spells the initials of the long phrase's content words.

    ``short`` is compared without hyphens, dots and spaces, case ignored, after dropping a
    final generic noun ("L-OCR task" -> "locr"). The long phrase needs at least two content
    words, and their initials at least two letters.
    """
    if len(long_content_words) < 2:
        return False
    initials = "".join(word[0] for word in long_content_words).lower()
    letters = _ACRONYM_JOINERS.sub("", _without_generic_tail(short)).lower()
    return len(letters) >= 2 and letters == initials


def is_known_text(info: TextInfo, is_known: WordCheck, min_known_share: float) -> bool:
    """It has a content lemma, and at least ``min_known_share`` of its alphabetic words are
    known (a text without alphabetic words passes the second test)."""
    if not info.lemmas:
        return False
    if not info.alpha_words:
        return True
    return sum(map(is_known, info.alpha_words)) / len(info.alpha_words) >= min_known_share


def safety_rejection(
    candidate: str,
    answer: str,
    question: str,
    info: Mapping[str, TextInfo],
    synsets: SynsetLookup,
    is_known: WordCheck,
    config: DistractorConfig,
    answer_type: str = "CONCEPT",
) -> str | None:
    """The first safety filter the candidate fails, or None. ``info`` maps texts to their
    parse (``TextInfo``)."""
    own, theirs = info[candidate], info[answer]
    if shares_most_lemmas(own.lemmas, theirs.lemmas) or shares_most_lemmas(
        theirs.lemmas, own.lemmas
    ):
        return LEMMA_OVERLAP
    if synsets(candidate) & synsets(answer):
        return SYNONYM
    if is_acronym(candidate, theirs.content_words) or is_acronym(answer, own.content_words):
        return ACRONYM
    if own.head is not None and own.head == theirs.head and own.head not in GENERIC_NOUNS:
        return SAME_HEAD
    if leaks_answer(question, candidate):
        return IN_QUESTION
    if length_mismatch(candidate, answer, config):
        return LENGTH_MISMATCH
    if answer_type not in NUMERIC_TYPES and not is_known_text(
        own, is_known, config.min_known_share
    ):
        return NOT_WORD_LIKE
    return None


def unique_candidates(texts: Sequence[str], answer: str) -> list[str]:
    """``texts`` without blanks, the answer, and repeats (case and spacing ignored), in
    order."""
    seen = {_key(answer)}
    unique = []
    for text in texts:
        key = _key(text)
        if key and key not in seen:
            seen.add(key)
            unique.append(text)
    return unique


def _key(text: str) -> str:
    return " ".join(text.lower().split())


# --- MMR -------------------------------------------------------------------------------------


def mmr_select(relevance: np.ndarray, vectors: np.ndarray, k: int, lam: float) -> list[int]:
    """Indices of up to ``k`` items picked by MMR, in the order picked.

    Each pick maximises ``lam * relevance - (1 - lam) * max cosine to the items already
    picked``; ``vectors`` are unit-length rows. Ties go to the earlier item.
    """
    chosen: list[int] = []
    remaining = list(range(len(relevance)))
    while remaining and len(chosen) < k:
        if chosen:
            redundancy = (vectors[remaining] @ vectors[chosen].T).max(axis=1)
        else:
            redundancy = np.zeros(len(remaining))
        scores = lam * relevance[remaining] - (1 - lam) * redundancy
        chosen.append(remaining.pop(int(np.argmax(scores))))
    return chosen


# --- Numeric distractors ---------------------------------------------------------------------

_NUMBER = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\d,]|\.\d)")
NUMBER_WORDS = (
    *("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"),
    *("eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen"),
    *("eighteen", "nineteen", "twenty"),
)
_NUMBER_WORD = re.compile(rf"\b({'|'.join(NUMBER_WORDS)})\b", re.IGNORECASE)
OFFSETS = (-3, -2, -1, 1, 2, 3)


def _is_year(text: str, value: Decimal) -> bool:
    return "," not in text and value == value.to_integral() and 1000 <= value <= 2100


def _step(value: Decimal, decimals: int) -> Decimal:
    """A round step about the size of the value's leading digit: 150 -> 50, 2.5 -> 0.5,
    7 -> 1; never below the value's last decimal place."""
    unit = Decimal(1).scaleb(-decimals)
    if value == 0:
        return max(Decimal(1), unit)
    if decimals == 0 and abs(value) <= 10:
        return Decimal(1)
    leading = Decimal(1).scaleb(abs(value).adjusted())  # 10 ** floor(log10(|value|))
    return max(leading / 2, unit)


def _plausible(new: Decimal, old: Decimal, answer: str, answer_type: str) -> bool:
    if old > 0 and new <= 0:
        return False
    if (answer_type == "PERCENT" or "%" in answer) and old <= 100 and new > 100:
        return False
    return not (answer_type == "DATE" and old <= 31 and not 1 <= new <= 31)


def _format(value: Decimal, decimals: int, thousands: bool) -> str:
    return f"{value:,.{decimals}f}" if thousands else f"{value:.{decimals}f}"


def numeric_variants(answer: str, answer_type: str, seed: str = "") -> list[str]:
    """Nearby values in the answer's format, in a random order fixed by ``seed``.

    The number replaced is the last year-like one (1000-2100) of a date, else the first
    number; the text around it ("$", "%", "million", "s") is kept, as are its decimals and
    thousands separators. Years move by 1 to 3 (or 5 and 10) years, decades ("1990s") by
    decades, other numbers by multiples of a round step (``_step``), staying positive, a
    percentage at most 100 and a day of the month within 1-31. A number word ("three") is
    replaced by number words. Every value differs from the answer and from each other.
    Empty if the answer has no number.
    """
    rng = random.Random(f"{seed}:{answer}")
    matches = list(_NUMBER.finditer(answer))
    if not matches:
        return _word_variants(answer, rng)
    years = [m for m in matches if _is_year(m.group(0), Decimal(m.group(0).replace(",", "")))]
    match = years[-1] if answer_type == "DATE" and years else matches[0]
    integer, fraction = match.group(1), match.group(2) or ""
    decimals = len(fraction) - 1 if fraction else 0
    value = Decimal(integer.replace(",", "") + fraction)
    if _is_year(match.group(0), value) and value % 10 == 0 and answer[match.end() :][:1] == "s":
        offsets: Sequence[Decimal] = [Decimal(10 * o) for o in OFFSETS]  # "the 1990s"
    elif _is_year(match.group(0), value):
        offsets = [Decimal(o) for o in (-10, -5, *OFFSETS, 5, 10)]
    else:
        step = _step(value, decimals)
        offsets = [step * o for o in OFFSETS]
    values = [value + offset for offset in offsets]
    values = [v for v in values if _plausible(v, value, answer, answer_type)]
    rng.shuffle(values)
    before, after = answer[: match.start()], answer[match.end() :]
    texts = [before + _format(v, decimals, "," in integer) + after for v in values]
    return unique_candidates(texts, answer)


def _word_variants(answer: str, rng: random.Random) -> list[str]:
    match = _NUMBER_WORD.search(answer)
    if not match:
        return []
    word = match.group(1)
    value = NUMBER_WORDS.index(word.lower())
    others = [v for v in range(max(1, value - 3), min(len(NUMBER_WORDS), value + 4)) if v != value]
    rng.shuffle(others)

    def cased(new: str) -> str:
        return new.capitalize() if word[0].isupper() else new

    return [
        answer[: match.start()] + cased(NUMBER_WORDS[v]) + answer[match.end() :] for v in others
    ]


# --- The stage -------------------------------------------------------------------------------


def _unit_rows(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=float)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


class _Embeddings:
    """Unit-length embeddings of texts, each text encoded once."""

    def __init__(self, embed: "Encoder") -> None:
        self.embed = embed
        self.vectors: dict[str, np.ndarray] = {}

    def add(self, texts: Sequence[str]) -> None:
        new = list(dict.fromkeys(t for t in texts if t not in self.vectors))
        if new:
            self.vectors.update(zip(new, _unit_rows(self.embed(new)), strict=True))

    def similarity(self, a: str, b: str) -> float:
        return float(self.vectors[a] @ self.vectors[b])


def make_mcq(result: FilterResult, distractors: list[Distractor], seed: int) -> MCQ:
    """The MCQ of an accepted question, options shuffled with a seed fixed per question."""
    q = result.question
    options = [q.answer.text, *(d.text for d in distractors)]
    random.Random(f"{seed}:{q.question}:{q.answer.text}").shuffle(options)
    return MCQ(
        question=q.question,
        answer=q.answer,
        distractors=distractors,
        options=options,
        correct_index=options.index(q.answer.text),
        sentence=q.sentence.text,
        page=q.sentence.page,
        section_index=q.sentence.section_index,
    )


def build_mcqs(
    results: Sequence[FilterResult],
    pool: dict[str, list[str]],
    embed: "Encoder | None" = None,
    analyse: Analyser | None = None,
    synsets: SynsetLookup | None = None,
    is_known: WordCheck | None = None,
    config: DistractorConfig | None = None,
    word_counts: Mapping[str, int] | None = None,
) -> list[DistractorOutcome]:
    """Distractors and the MCQ for each accepted question, one outcome per question.

    ``pool`` is ``AnswerExtraction.pool`` and ``word_counts`` the document's
    ``Document.word_counts``. ``embed`` defaults to the MiniLM encoder of ranking,
    ``analyse`` to ``spacy_analysis``, ``synsets`` to ``wordnet_synsets`` and ``is_known``
    to ``document_word_check(word_counts)``. Parses and embeddings are computed in one
    batch for all questions.
    """
    config = config or DistractorConfig()
    if embed is None:
        from mcqgen.ranking import encode as embed
    analyse = analyse or spacy_analysis
    synsets = synsets or wordnet_synsets
    is_known = is_known or document_word_check(word_counts)
    accepted = [r for r in results if r.accepted]

    candidates = [
        unique_candidates(
            other_entries(pool, r.question.answer.answer_type, r.question.answer.text),
            r.question.answer.text,
        )
        for r in accepted
    ]
    texts = list(
        dict.fromkeys(
            t
            for r, cs in zip(accepted, candidates, strict=True)
            for t in (r.question.answer.text, *cs)
        )
    )
    info = dict(zip(texts, analyse(texts), strict=True))

    verdicts: list[list[CandidateVerdict]] = []
    for r, cs in zip(accepted, candidates, strict=True):
        answer, question = r.question.answer, r.question.question
        verdicts.append(
            [
                CandidateVerdict(
                    c,
                    safety_rejection(
                        c,
                        answer.text,
                        question,
                        info,
                        synsets,
                        is_known,
                        config,
                        answer.answer_type,
                    ),
                )
                for c in cs
            ]
        )

    embeddings = _Embeddings(embed)
    embeddings.add(
        [r.question.answer.text for r in accepted]
        + [v.text for vs in verdicts for v in vs if v.reason is None]
    )

    outcomes = []
    for r, vs in zip(accepted, verdicts, strict=True):
        answer, question = r.question.answer, r.question.question
        band = []
        for v in vs:
            if v.reason is not None:
                continue
            v.similarity = embeddings.similarity(v.text, answer.text)
            if v.similarity < config.min_similarity:
                v.reason = TOO_DISSIMILAR
            elif v.similarity > config.max_similarity:
                v.reason = TOO_SIMILAR
            else:
                band.append(v)
        relevance = np.array([v.similarity for v in band])
        vectors = np.array([embeddings.vectors[v.text] for v in band])
        order = mmr_select(relevance, vectors, config.count, config.mmr_lambda)
        picked = set(order)
        for i, v in enumerate(band):
            if i not in picked:
                v.reason = NOT_SELECTED
        distractors = [Distractor(band[i].text, band[i].similarity, POOL) for i in order]

        if len(distractors) < config.count and answer.answer_type in NUMERIC_TYPES:
            taken = [answer.text, *(d.text for d in distractors)]
            generated = [
                text
                for text in unique_candidates(
                    numeric_variants(answer.text, answer.answer_type, str(config.seed)), ""
                )
                if _key(text) not in {_key(t) for t in taken} and not leaks_answer(question, text)
            ][: config.count - len(distractors)]
            embeddings.add(generated)
            distractors += [
                Distractor(t, embeddings.similarity(t, answer.text), GENERATED) for t in generated
            ]

        if len(distractors) < config.count:
            outcomes.append(DistractorOutcome(r, None, INSUFFICIENT_DISTRACTORS, vs))
        else:
            outcomes.append(DistractorOutcome(r, make_mcq(r, distractors, config.seed), None, vs))
    return outcomes

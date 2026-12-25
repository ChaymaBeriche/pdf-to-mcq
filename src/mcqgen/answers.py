"""Choose, in each selected sentence, the span a question will ask for.

Candidates come from the spaCy parse segmentation kept on every ``Sentence`` (nothing is
parsed again):

- named entities of a whitelisted label (``ENTITY_LABELS``), typed by that label;
- noun chunks, typed "CONCEPT". A noun chunk that overlaps a kept entity is dropped: the
  entity is the more precise answer ("Marie Curie" rather than "French physicist Marie
  Curie").

Leading determiners and possessive pronouns are trimmed from both ("the synthesis" ->
"synthesis"), then candidates that would make poor answers are filtered out (see
``rejection_reason``).

Scores: the subject of a definition ("X is the Y of Z") gets the highest score, since the
sentence is about it; a CONCEPT scores by the mean TF-IDF weight of its lemmas, with the
document weights ranking computed; an entity gets a fixed base score, numeric entities a
little less (a date or count is easy to ask for but often trivia).

A multiple-choice question also needs wrong options of the same kind. Every candidate of
every kept sentence goes into a document-wide answer pool, grouped by type; a candidate whose
type has fewer than 3 other distinct entries is penalised, as no distractors could be drawn
for it. The pool is returned for the distractor stage.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

from spacy.tokens import Span

from mcqgen.ranking import RankingConfig, content_lemma, tfidf_weights
from mcqgen.schemas import AnswerExtraction, AnswerSpan, RankedSentence, Sentence, SentenceAnswers

if TYPE_CHECKING:
    from nltk.stem.snowball import SnowballStemmer

CONCEPT = "CONCEPT"
NER = "ner"
NOUN_CHUNK = "noun_chunk"

ENTITY_LABELS = frozenset(
    {
        "PERSON",
        "ORG",
        "GPE",
        "LOC",
        "NORP",
        "PRODUCT",
        "EVENT",
        "WORK_OF_ART",
        "LAW",
        "LANGUAGE",
        "DATE",
        "TIME",
        "CARDINAL",
        "PERCENT",
        "QUANTITY",
        "MONEY",
    }
)
NUMERIC_LABELS = frozenset({"CARDINAL", "PERCENT", "QUANTITY", "MONEY", "DATE", "TIME"})

# Words trimmed from the start of a candidate, with any token the tagger calls a determiner
# or possessive pronoun (tags DT, PDT, PRP$, WP$). Listed as words too because the tagger
# sometimes tags a leading "the" PRON.
LEADING_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "this",
        "that",
        "these",
        "those",
        "its",
        "their",
        "his",
        "her",
        "our",
        "my",
        "your",
        "whose",
        "each",
        "every",
        "some",
        "any",
        "all",
        "both",
        "such",
        "another",
    }
)
_LEADING_TAGS = frozenset({"DT", "PDT", "PRP$", "WP$"})

# Nouns too vague to be an answer on their own: "What does the paper propose? A method." A
# candidate is rejected when it is one of these alone (after trimming); "gradient descent
# method" is kept. Matched on the lemma, so plurals are caught too.
GENERIC_NOUNS = frozenset(
    {
        "method",
        "approach",
        "model",
        "task",
        "way",
        "thing",
        "result",
        "paper",
        "work",
        "set",
        "number",
        "example",
        "problem",
        "part",
        "case",
        "type",
        "kind",
        "form",
        "system",
        "process",
        "technique",
        "step",
        "idea",
        "issue",
        "aspect",
        "factor",
        "feature",
        "value",
        "use",
        "point",
        "level",
        "amount",
        "term",
        "fact",
        "item",
        "element",
        "area",
        "study",
        "section",
        "chapter",
        "figure",
        "table",
        "question",
        "answer",
        "lot",
        "time",
        "people",
        # Heads of adverbial phrases: "for instance", "in the future", "at the end".
        "instance",
        "future",
        "end",
        "majority",
        "rest",
    }
)

# Reasons for a rejection, returned by rejection_reason.
EMPTY = "empty"
TOO_MANY_TOKENS = "too_many_tokens"
PRONOUN = "pronoun"
STOP_WORDS_ONLY = "stop_words_only"
GENERIC_NOUN = "generic_noun"
REPEATED_IN_SENTENCE = "repeated_in_sentence"
ANSWER_LEAK = "answer_leak"
BROKEN_SPAN = "broken_span"
TOO_MUCH_OF_SENTENCE = "too_much_of_sentence"
TOO_FEW_LETTERS = "too_few_letters"
NOT_ALPHABETIC = "not_alphabetic"

# Reasons on AnswerSpan.reasons.
DEFINITION_SUBJECT = "definition_subject"
ENTITY = "entity"
NUMERIC_ENTITY = "numeric_entity"
CONCEPT_TFIDF = "concept_tfidf"  # written "concept_tfidf=0.61"
FEW_DISTRACTORS = "few_distractors"


@dataclass(frozen=True)
class AnswerConfig:
    """Attributes:
    max_tokens: a candidate has at most this many words (tokens other than punctuation).
    max_sentence_share: a candidate covers at most this share of the sentence's words: a
        question that blanks most of its sentence gives nothing to go on.
    min_letters: a candidate has at least this many letters, unless it is a numeric
        entity: single-letter variables ("X", "B") make empty questions.
    min_alpha_share: at least this share of a candidate's words are alphabetic, unless it
        is a numeric entity; it rejects formula fragments and reference numbers.
    definition_score: score of the subject of a definition; above every other score
        (CONCEPT scores are at most 1, entity scores are the base scores below).
    entity_score: score of a non-numeric entity.
    numeric_entity_score: score of a numeric entity (``NUMERIC_LABELS``).
    min_distractors: a candidate needs this many other distinct pool entries of its type.
    few_distractors_penalty: the score of a candidate short of distractors is multiplied
        by this.
    alternatives: how many runner-up candidates to keep per sentence.
    tfidf_min_df: as ``RankingConfig.tfidf_min_df``: lemmas in fewer sentences weigh 0.
    """

    max_tokens: int = 6
    max_sentence_share: float = 0.5
    min_letters: int = 2
    min_alpha_share: float = 0.5
    definition_score: float = 1.5
    entity_score: float = 0.6
    numeric_entity_score: float = 0.5
    min_distractors: int = 3
    few_distractors_penalty: float = 0.3
    alternatives: int = 2
    tfidf_min_df: int = RankingConfig().tfidf_min_df


@dataclass(frozen=True)
class Candidate:
    """A possible answer: a span of the sentence's parse, and its type and source."""

    span: Span
    answer_type: str
    source: str

    @property
    def text(self) -> str:
        return self.span.text


# --- Candidates ------------------------------------------------------------------------------


def _words(span: Span) -> list:
    return [token for token in span if not (token.is_punct or token.is_space)]


def trim(span: Span) -> Span:
    """The span without leading determiners or possessive pronouns, nor edge punctuation."""
    start, end = 0, len(span)
    while start < end and (
        span[start].is_punct
        or span[start].is_space
        or span[start].lower_ in LEADING_WORDS
        or span[start].tag_ in _LEADING_TAGS
    ):
        start += 1
    while end > start and (span[end - 1].is_punct or span[end - 1].is_space):
        end -= 1
    return span[start:end]


def occurrences(text: str, sentence_text: str) -> int:
    """How often ``text`` occurs in the sentence as whole words, case ignored.

    "cell" is not found in "cells", but "Rule" is found in "the rule". It catches what
    ``leaks_answer`` cannot see: short acronyms ("TB") and numbers are not content lemmas.
    """
    pattern = rf"(?<!\w){re.escape(text)}(?!\w)"
    return len(re.findall(pattern, sentence_text, re.IGNORECASE))


@lru_cache(maxsize=1)
def _snowball() -> "SnowballStemmer":
    from nltk.stem.snowball import SnowballStemmer

    return SnowballStemmer("english")


@lru_cache(maxsize=16384)
def stem(word: str) -> str:
    """The Snowball (English) stem of a word: "convolutional" and "convolutions" both give
    "convolut", where their lemmas ("convolutional", "convolution") differ."""
    return _snowball().stem(word)


def shared_lemmas(own: Iterable[str], other: Iterable[str]) -> tuple[int, int]:
    """(shared, total): how many of ``own``'s distinct content lemmas, generic nouns left
    out, are in ``other``, and how many there are. A lemma is in ``other`` when it is one of
    its lemmas or has the Snowball stem of one: words of one family count as the same."""
    lemmas = set(own) - GENERIC_NOUNS
    other = set(other)
    other_stems = {stem(lemma) for lemma in other}
    shared = sum(lemma in other or stem(lemma) in other_stems for lemma in lemmas)
    return shared, len(lemmas)


def shares_most_lemmas(own: Iterable[str], other: Iterable[str]) -> bool:
    """More than half of ``own``'s distinct content lemmas, generic nouns left out, are in
    ``other``, as lemmas or Snowball stems (``shared_lemmas``). False when ``own`` has no such
    lemma."""
    shared, total = shared_lemmas(own, other)
    return total > 0 and 2 * shared > total


def leaks_answer(span: Span, sentence: Sentence) -> bool:
    """More than half of the span's distinct content lemmas occur again outside the span, as
    the same lemma or a word with the same Snowball stem ("[convolutions] ... convolutional").

    The question would show the answer elsewhere: "concentrate on [region] ... ignoring
    regions" (1 of 1), "TableBank (TB): [TableBank model] recognizes..." (1 of 1, "model"
    being generic). Exactly half or less is only a hint and is kept: "[predefined rules]
    and predefined parameters" (1 of 2), "[Alpha-Numeric Tokens] ... LATEX Tokens" (1 of 3).
    Generic nouns are left out of the count, so "The [TSR task] differs from the L-OCR task"
    keeps "TSR task"; stop words, numbers and lemmas under 3 characters are not content
    lemmas (see ``ranking.content_lemma``).
    """
    if sentence.span is None:
        return False
    own = {lemma for token in span if (lemma := content_lemma(token)) is not None}
    outside = {
        lemma
        for token in sentence.span
        if not span.start <= token.i < span.end and (lemma := content_lemma(token)) is not None
    }
    return shares_most_lemmas(own, outside)


_BRACKETS = {")": "(", "]": "[", "}": "{", "”": "“"}


def is_broken(span: Span) -> bool:
    """The span cuts through a bracket, a quotation or a hyphenated word.

    Noun chunks of slide and paper text often start inside an enumerator ("ii) LATEX
    Tokens"), stop inside a formula ("Prior p(q") or a quotation ("time” t"), or end at the
    first half of a hyphenated word ("three sub" from "three sub-tasks").
    """
    stack: list[str] = []
    for char in span.text:
        if char in "([{“":
            stack.append(char)
        elif char in _BRACKETS and (not stack or stack.pop() != _BRACKETS[char]):
            return True
    if stack or span.text.count('"') % 2:
        return True
    text = span.doc.text
    before = text[span.start_char - 1] if span.start_char > 0 else " "
    after = text[span.end_char] if span.end_char < len(text) else " "
    return before in "-‐" or after in "-‐"


def rejection_reason(
    span: Span, answer_type: str, sentence: Sentence, config: AnswerConfig | None = None
) -> str | None:
    """Why the (trimmed) span cannot be an answer, or None when it can.

    Checked in order: no words; more than ``max_tokens`` words; only pronouns; only stop
    words; a lone generic noun (``GENERIC_NOUNS``); its text occurs more than once in the
    sentence, case ignored (``occurrences``); more than half of its content lemmas occur
    again in the sentence (``leaks_answer``); it cuts a bracket, quotation or hyphenated word
    (``is_broken``); it covers more than ``max_sentence_share`` of the sentence's words;
    unless a numeric entity, fewer than ``min_letters`` letters ("X", "B") or less than
    ``min_alpha_share`` of its words alphabetic.
    """
    config = config or AnswerConfig()
    words = _words(span)
    if not words:
        return EMPTY
    if len(words) > config.max_tokens:
        return TOO_MANY_TOKENS
    if all(token.pos_ == "PRON" for token in words):
        return PRONOUN
    if all(token.is_stop for token in words):
        return STOP_WORDS_ONLY
    if len(words) == 1 and words[0].lemma_.lower() in GENERIC_NOUNS:
        return GENERIC_NOUN
    if occurrences(span.text, sentence.text) != 1:
        return REPEATED_IN_SENTENCE
    if leaks_answer(span, sentence):
        return ANSWER_LEAK
    if is_broken(span):
        return BROKEN_SPAN
    if sentence.span is not None and len(words) > config.max_sentence_share * len(
        _words(sentence.span)
    ):
        return TOO_MUCH_OF_SENTENCE
    numeric = answer_type in NUMERIC_LABELS
    if not numeric and sum(char.isalpha() for char in span.text) < config.min_letters:
        return TOO_FEW_LETTERS
    alpha = sum(token.is_alpha for token in words)
    if not numeric and alpha / len(words) < config.min_alpha_share:
        return NOT_ALPHABETIC
    return None


def _overlaps(a: Span, b: Span) -> bool:
    return a.start < b.end and b.start < a.end


def candidates_of(sentence: Sentence, config: AnswerConfig | None = None) -> list[Candidate]:
    """The sentence's answer candidates that pass the filters, in reading order.

    Entities are filtered first; a noun chunk overlapping a kept entity is dropped.
    """
    if sentence.span is None:
        raise ValueError(f"sentence has no spaCy span: {sentence.text!r}")
    config = config or AnswerConfig()
    entities = []
    for ent in sentence.span.ents:
        if ent.label_ not in ENTITY_LABELS:
            continue
        span = trim(ent)
        if rejection_reason(span, ent.label_, sentence, config) is None:
            entities.append(Candidate(span, ent.label_, NER))
    chunks = []
    for chunk in sentence.span.noun_chunks:
        span = trim(chunk)
        if any(_overlaps(span, entity.span) for entity in entities):
            continue
        if rejection_reason(span, CONCEPT, sentence, config) is None:
            chunks.append(Candidate(span, CONCEPT, NOUN_CHUNK))
    return sorted(entities + chunks, key=lambda candidate: candidate.span.start)


# --- Pool ------------------------------------------------------------------------------------


def build_pool(candidate_lists: Iterable[Iterable[Candidate]]) -> dict[str, list[str]]:
    """Distinct candidate texts per answer type, deduplicated case-insensitively.

    The first spelling met is kept, and entries stay in the order met.
    """
    pool: dict[str, list[str]] = {}
    seen: set[tuple[str, str]] = set()
    for candidates in candidate_lists:
        for candidate in candidates:
            key = (candidate.answer_type, candidate.text.lower())
            if key not in seen:
                seen.add(key)
                pool.setdefault(candidate.answer_type, []).append(candidate.text)
    return pool


def other_entries(pool: dict[str, list[str]], answer_type: str, text: str) -> list[str]:
    """The pool entries of ``answer_type`` other than ``text`` (case ignored): distractors."""
    return [entry for entry in pool.get(answer_type, []) if entry.lower() != text.lower()]


# --- Scoring ---------------------------------------------------------------------------------


def definition_subject(sentence: Sentence) -> int | None:
    """Token index (in the doc) of the subject of a definition, or None.

    A definition here is a sentence whose root is a form of "be" with an attribute: "X is
    the synthesis of Y" (root "is", subject "X", attribute "synthesis").
    """
    if sentence.span is None:
        return None
    root = sentence.span.root
    if root.lemma_ != "be":
        return None
    children = list(root.children)
    if not any(child.dep_ == "attr" for child in children):
        return None
    for child in children:
        if child.dep_ == "nsubj":
            return child.i
    return None


def _offsets(span: Span, sentence: Sentence) -> tuple[int, int]:
    """Character offsets of the span within ``sentence.text`` (the stripped span text)."""
    assert sentence.span is not None
    full = sentence.span.text
    base = sentence.span.start_char + len(full) - len(full.lstrip())
    return span.start_char - base, span.end_char - base


def score_candidates(
    sentence: Sentence,
    candidates: Sequence[Candidate],
    weights: dict[str, float],
    max_idf: float,
    pool: dict[str, list[str]],
    config: AnswerConfig | None = None,
) -> list[AnswerSpan]:
    """Score the sentence's candidates, best first (ties: earlier in the sentence).

    ``weights`` are the sentence's lemma TF-IDF weights (``TfidfWeights.per_sentence``) and
    ``max_idf`` the document's highest IDF; a CONCEPT scores ``mean(weight / max_idf)`` over
    its content lemmas, each capped at 1, a lemma outside the vocabulary counting 0.
    """
    config = config or AnswerConfig()
    subject = definition_subject(sentence)
    answers = []
    for candidate in candidates:
        span = candidate.span
        if subject is not None and span.start <= subject < span.end:
            score, reasons = config.definition_score, [DEFINITION_SUBJECT]
        elif candidate.answer_type == CONCEPT:
            lemmas = [lemma for token in span if (lemma := content_lemma(token)) is not None]
            scaled = [
                min(weights.get(lemma, 0.0) / max_idf, 1.0) if max_idf > 0 else 0.0
                for lemma in lemmas
            ]
            score = sum(scaled) / len(scaled) if scaled else 0.0
            reasons = [f"{CONCEPT_TFIDF}={score:.2f}"]
        elif candidate.answer_type in NUMERIC_LABELS:
            score, reasons = config.numeric_entity_score, [NUMERIC_ENTITY]
        else:
            score, reasons = config.entity_score, [ENTITY]
        if len(other_entries(pool, candidate.answer_type, span.text)) < config.min_distractors:
            score *= config.few_distractors_penalty
            reasons.append(FEW_DISTRACTORS)
        start, end = _offsets(span, sentence)
        answers.append(
            AnswerSpan(
                text=span.text,
                start=start,
                end=end,
                answer_type=candidate.answer_type,
                source=candidate.source,
                score=score,
                reasons=tuple(reasons),
            )
        )
    return sorted(answers, key=lambda answer: (-answer.score, answer.start))


# --- Extraction ------------------------------------------------------------------------------


def extract_answers(
    sentences: Sequence[Sentence],
    selected: Sequence[RankedSentence],
    config: AnswerConfig | None = None,
) -> AnswerExtraction:
    """The best answer and alternatives for each selected sentence, and the answer pool.

    ``sentences`` must be the whole document's, kept and dropped, as segmentation returns
    them: all of them count toward IDF, and the kept ones fill the pool. ``selected`` are
    the sentences ranking chose, in the order to return them.
    """
    config = config or AnswerConfig()
    weights = tfidf_weights(sentences, config.tfidf_min_df)
    index = {id(sentence): i for i, sentence in enumerate(sentences)}
    candidates = {id(s): candidates_of(s, config) for s in sentences if s.keep}
    pool = build_pool(candidates.values())

    answers = []
    for ranked in selected:
        sentence = ranked.sentence
        found = candidates.get(id(sentence))
        if found is None:  # not among the kept sentences given
            found = candidates_of(sentence, config)
        position = index.get(id(sentence))
        sentence_weights = weights.per_sentence[position] if position is not None else {}
        scored = score_candidates(sentence, found, sentence_weights, weights.max_idf, pool, config)
        answers.append(
            SentenceAnswers(
                ranked=ranked,
                answer=scored[0] if scored else None,
                alternatives=scored[1 : 1 + config.alternatives],
            )
        )
    return AnswerExtraction(answers=answers, pool=pool)

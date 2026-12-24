"""Split extracted blocks into sentences and decide which ones a question can be built from.

This stage only checks that a sentence is well-formed enough for question generation: long
enough, short enough, a clause with a verb and its subject, made of real words, and not an
author line or a lead-in to a list. Whether a sentence is worth asking about is the next
stage's job: nothing is ranked here.

A period after a common abbreviation ("e.g.", "et al.", "Fig.") never ends a sentence: a
pipeline component placed before the parser marks the next token as no sentence start, and
the parser respects it.

Every block is parsed once with the full spaCy pipeline (tagger, parser, entities), and each
``Sentence`` keeps its spaCy span, so answer extraction reuses the entities without parsing
the text again.
"""

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span
from spacy.vocab import Vocab

from mcqgen.extraction import in_wordnet
from mcqgen.schemas import Document, Sentence

MODEL = "en_core_web_lg"

# Reasons a sentence can be dropped, in the order they are checked (the first match is kept).
TOO_SHORT = "too_short"
TOO_LONG = "too_long"
NO_CLAUSE = "no_clause"
DANGLING_END = "dangling_end"
NOT_REAL_WORDS = "not_real_words"
CONTACT_INFO = "contact_info"
ENDS_WITH_COLON = "ends_with_colon"
DROP_REASONS = (
    TOO_SHORT,
    TOO_LONG,
    NO_CLAUSE,
    DANGLING_END,
    NOT_REAL_WORDS,
    CONTACT_INFO,
    ENDS_WITH_COLON,
)


@dataclass(frozen=True)
class SegmentationConfig:
    """Thresholds, tuned on the sample PDFs with scripts/inspect_segmentation.py.

    Attributes:
        min_words: fewer words than this is too short to carry a question. 5 keeps the
            shortest definitions, a subject, "is" and a two-word noun phrase.
        max_words: more words than this is too long to turn into one question: on the
            samples, such "sentences" are run-on slide bullets or unsplit tables.
        min_known_share: among alphabetic tokens, the share of known words must reach this.
            On the samples, the lowest real sentence (a list of software package names)
            scores 0.81, and a slide table read as one line of cut-off words 0.62.
        min_alpha_share: among tokens that are not punctuation, the share of alphabetic ones
            must reach this. It catches formulas and lines of numbers, whose few words are
            all known. On the samples, formula lines score up to 0.58, and the lowest real
            sentence (a fact with several numbers and a product of dimensions) 0.63.
        min_document_count: a word unknown to spaCy's vectors and to WordNet still counts as
            known when the document uses it at least this often. A plain "in the document"
            test would accept every word, since each sentence comes from the document:
            recurring names and acronyms pass, one-off garble fails.
    """

    min_words: int = 5
    max_words: int = 60
    min_known_share: float = 0.75
    min_alpha_share: float = 0.6
    min_document_count: int = 2


# Abbreviations whose period never ends a sentence, lowercased and without that period. The
# tokenizer keeps some with their period ("e.g.") and splits others ("Fig", "."): both work.
ABBREVIATIONS = frozenset({"e.g", "i.e", "etc", "vs", "fig", "eq", "cf"})
_ABBREVIATION_COMPONENT = "abbreviation_boundaries"


def _ends_abbreviation(doc: Doc, i: int) -> bool:
    """Whether token ``i`` is a period, attached or not, that closes an abbreviation."""
    token = doc[i]
    if token.text.endswith(".") and len(token) > 1:
        word, previous = token.text[:-1].lower(), (doc[i - 1].lower_ if i > 0 else "")
    elif token.text == "." and i > 0 and not doc[i - 1].whitespace_:
        word, previous = doc[i - 1].lower_, (doc[i - 2].lower_ if i > 1 else "")
    else:
        return False
    return word in ABBREVIATIONS or (word == "al" and previous == "et")


@Language.component(_ABBREVIATION_COMPONENT)
def abbreviation_boundaries(doc: Doc) -> Doc:
    """Forbid a sentence start right after an abbreviation's period."""
    for i in range(len(doc) - 1):
        if _ends_abbreviation(doc, i):
            doc[i + 1].is_sent_start = False
    return doc


@lru_cache(maxsize=1)
def load_nlp() -> Language:
    """The spaCy pipeline, loaded once per process, with abbreviation-aware sentence splits."""
    nlp = spacy.load(MODEL)
    nlp.add_pipe(_ABBREVIATION_COMPONENT, before="parser")
    return nlp


# --- Filters ---------------------------------------------------------------------------------

_EMAIL = re.compile(r"[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+")
_URL = re.compile(
    r"\b(?:https?://|ftp://|www\.)\S+"
    r"|\b[\w\-]+(?:\.[\w\-]+)*\.(?:com|org|net|edu|gov|io|info)(?:/\S*)?\b",
    re.IGNORECASE,
)


def count_words(span: Span) -> int:
    """Tokens with at least one letter or digit: punctuation and symbols are not words."""
    return sum(1 for token in span if any(char.isalnum() for char in token.text))


_SUBJECTS = frozenset({"nsubj", "nsubjpass", "csubj", "csubjpass"})
_NOMINALS = frozenset({"NOUN", "PROPN", "PRON", "NUM"})


def has_clause(span: Span) -> bool:
    """The root is a verb with a subject, or an expletive "there" followed by a noun.

    Imperatives ("Fill in the values."), subjectless bullets ("Can be used for X.") and
    titles fail: none can be turned into a question about a stated fact.
    """
    root = span.root
    if root.pos_ not in ("VERB", "AUX"):
        return False
    children = list(root.children)
    if any(child.dep_ in _SUBJECTS for child in children):
        return True
    return any(
        expl.dep_ == "expl"
        and expl.lower_ == "there"
        and any(child.i > expl.i and child.pos_ in _NOMINALS for child in children)
        for expl in children
    )


_DANGLING_POS = frozenset({"ADP", "CCONJ", "SCONJ", "DET"})
# An ADP the parser attaches as a verb particle ("went up", "turned off") or as an adverb
# ("shown below") completes the phrase.
_COMPLETE_ADP_DEPS = frozenset({"prt", "advmod"})
# Articles never end a sentence, but the tagger calls a final "the" PRON, not DET.
_ARTICLES = frozenset({"a", "an", "the"})


def has_dangling_end(span: Span) -> bool:
    """The sentence stops mid-phrase: on a comma, or on a word that needs a continuation.

    A preposition, conjunction or determiner as the last word ("We split the data as"), or a
    trailing comma ("If each class is a mixture,"), means the text was cut, usually at a
    slide line or block boundary.

    Known limitation: a stranded preposition ("the dataset we worked with.") is dropped
    too: the parse cannot tell it from a cut one ("one of").
    """
    if span.text.rstrip().endswith(","):
        return True
    words = [token for token in span if not (token.is_punct or token.is_space)]
    if not words:
        return False
    last = words[-1]
    if last.lower_ in _ARTICLES:
        return True
    if last.pos_ == "ADP" and last.dep_ in _COMPLETE_ADP_DEPS:
        return False
    return last.pos_ in _DANGLING_POS


def known_word_checker(
    vocab: Vocab, word_counts: Mapping[str, int], min_document_count: int
) -> Callable[[str], bool]:
    """Known words: with a spaCy vector, in WordNet, or used often enough in the document."""

    def is_known(word: str) -> bool:
        lower = word.lower()
        return (
            vocab.has_vector(lower)
            or vocab.has_vector(word)
            or in_wordnet(word)
            or word_counts.get(lower, 0) >= min_document_count
        )

    return is_known


def has_real_words(span: Span, is_known: Callable[[str], bool], config: SegmentationConfig) -> bool:
    """Enough of the tokens are alphabetic, and enough of those are known words."""
    tokens = [token for token in span if not (token.is_punct or token.is_space)]
    alpha = [token.text for token in tokens if token.is_alpha]
    if not tokens or len(alpha) / len(tokens) < config.min_alpha_share:
        return False
    return sum(map(is_known, alpha)) / len(alpha) >= config.min_known_share


def has_contact_info(text: str) -> bool:
    return bool(_EMAIL.search(text) or _URL.search(text))


def drop_reason(
    span: Span, is_known: Callable[[str], bool], config: SegmentationConfig
) -> str | None:
    """The first filter the sentence fails, or None when a question can be built from it."""
    words = count_words(span)
    text = span.text.strip()
    if words < config.min_words:
        return TOO_SHORT
    if words > config.max_words:
        return TOO_LONG
    if not has_clause(span):
        return NO_CLAUSE
    if has_dangling_end(span):
        return DANGLING_END
    if not has_real_words(span, is_known, config):
        return NOT_REAL_WORDS
    if has_contact_info(text):
        return CONTACT_INFO
    if text.endswith(":"):
        return ENDS_WITH_COLON
    return None


# --- Segmentation ----------------------------------------------------------------------------


def segment_document(
    document: Document,
    config: SegmentationConfig | None = None,
    nlp: Language | None = None,
) -> list[Sentence]:
    """Every sentence of the document, kept and dropped, in reading order.

    Sentences are numbered within their section (``Sentence.position``), counting dropped
    ones, so a sentence's neighbours are the ones at ``position ± 1`` in the same section.
    """
    config = config or SegmentationConfig()
    nlp = nlp or load_nlp()
    is_known = known_word_checker(nlp.vocab, document.word_counts, config.min_document_count)

    located = [
        (section_index, block_index, block)
        for section_index, section in enumerate(document.sections)
        for block_index, block in enumerate(section.blocks)
    ]
    docs = nlp.pipe(block.text for _, _, block in located)

    sentences: list[Sentence] = []
    positions = [0] * len(document.sections)
    for (section_index, block_index, block), doc in zip(located, docs, strict=True):
        for span in doc.sents:
            text = span.text.strip()
            if not text:
                continue
            reason = drop_reason(span, is_known, config)
            sentences.append(
                Sentence(
                    text=text,
                    section_index=section_index,
                    page=block.page,
                    block_index=block_index,
                    position=positions[section_index],
                    keep=reason is None,
                    drop_reason=reason,
                    span=span,
                )
            )
            positions[section_index] += 1
    return sentences

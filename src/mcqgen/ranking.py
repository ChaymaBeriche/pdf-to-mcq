"""Rank kept sentences by how worth asking about they are, and choose N across sections.

Segmentation decided which sentences a question CAN be built from; this stage decides which
are worth asking. Two signals are combined within each section:

- TF-IDF salience: the mean TF-IDF weight of a sentence's content words (lemmas of at least
  3 characters, without stop words, punctuation or numbers, read from the segmentation spans:
  nothing is parsed again), counting only lemmas found in at least 2 sentences. IDF is
  computed over every sentence of the whole document, kept and dropped, so a term that runs
  through every chapter weighs less than one specific to a chapter.
- Embedding centrality: cosine similarity of the sentence's MiniLM embedding to the centroid
  of its section's kept sentences: how representative of the section it is.

Both are min-max normalised within the section and mixed into one relevance. MMR then orders
the section's sentences so that each pick is relevant but not a near-copy of earlier picks,
and the N questions are split across sections in proportion to their kept sentences.

Two rules demote sentences that make poor questions whatever their scores: a sentence about
the document itself ("In this section, we describe...") is never selected, and a sentence
whose subject is a pronoun ("It reduces...") has its relevance cut, since the question would
not say what "it" is.
"""

import os
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from mcqgen.schemas import RankedSentence, Sentence

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer
    from spacy.tokens import Token

# Hugging Face reads this when first imported: models must load from the local cache only.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Embeds texts into unit-length vectors, one row per text.
Encoder = Callable[[list[str]], np.ndarray]

# Flags on RankedSentence.
META_DISCOURSE = "meta_discourse"
PRONOUN_SUBJECT = "pronoun_subject"

# Meta-discourse: the sentence talks about the document, not its subject. Matched
# case-insensitively anywhere in the sentence; whole words only.
META_DISCOURSE_PATTERNS: tuple[str, ...] = (
    r"\bthis (?:paper|article|chapter)\b",  # "this paper proposes..."
    r"\bin this section\b",
    r"\bsections?\s+\d+",  # "Section 3", "sections 4 and 5"
    r"\bthe rest of the paper\b",
    r"\borgani[sz]ed as follows\b",
    r"\boutline of\b",  # "Outline of the paper"
    r"\bwe (?:introduce|present|describe)\b",
    r"\bin the next section\b",
)
_META_DISCOURSE = re.compile("|".join(META_DISCOURSE_PATTERNS), re.IGNORECASE)

# A root-verb subject that is one of these pronouns, or a noun owned by "its" / "their"
# ("Their method..."), refers back to an earlier sentence.
SUBJECT_PRONOUNS = frozenset({"it", "they", "this", "these", "he", "she"})
POSSESSIVE_PRONOUNS = frozenset({"its", "their"})
_SUBJECT_DEPS = frozenset({"nsubj", "nsubjpass"})


@dataclass(frozen=True)
class RankingConfig:
    """Attributes:
    tfidf_weight: ``w`` in ``relevance = w * tfidf + (1 - w) * centrality``.
    tfidf_min_df: a lemma counts toward TF-IDF only if this many sentences of the document
        use it. Without it, a variable, a figure or a typo used once gets the highest IDF,
        and the mean favoured sentences made of notation (formula lines topped the samples).
    mmr_lambda: ``lambda`` in ``lambda * relevance - (1 - lambda) * redundancy``; 1 ranks by
        relevance alone, lower values push harder against near-duplicates.
    pronoun_penalty: relevance is multiplied by this when the subject is a pronoun.
    """

    tfidf_weight: float = 0.5
    tfidf_min_df: int = 2
    mmr_lambda: float = 0.7
    pronoun_penalty: float = 0.5


# --- Embeddings ------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def load_embedder() -> "SentenceTransformer":
    """The sentence embedding model, loaded once per process from the local cache."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL)


def encode(texts: list[str]) -> np.ndarray:
    """Unit-length MiniLM embeddings, one row per text."""
    if not texts:
        return np.zeros((0, 0))
    return np.asarray(load_embedder().encode(texts, normalize_embeddings=True))


# --- Scores ----------------------------------------------------------------------------------


MIN_LEMMA_CHARS = 3


def content_lemma(token: "Token") -> str | None:
    """The token's lowercased lemma if it is a content word, else None.

    Left out: stop words, punctuation, numbers (digits or number words: "42", "1,000",
    "three"), tokens without a letter, and lemmas shorter than 3 characters, mostly
    variables ("x", "xi") and unit or symbol fragments.
    """
    if token.is_stop or token.is_punct or token.is_space or token.like_num:
        return None
    lemma = token.lemma_.lower()
    if len(lemma) >= MIN_LEMMA_CHARS and any(char.isalpha() for char in lemma):
        return lemma
    return None


def content_lemmas(sentence: Sentence) -> list[str]:
    """Lowercased lemmas of the sentence's content words (see ``content_lemma``)."""
    if sentence.span is None:
        raise ValueError(f"sentence has no spaCy span: {sentence.text!r}")
    return [lemma for token in sentence.span if (lemma := content_lemma(token)) is not None]


def _identity(lemmas: list[str]) -> list[str]:
    return lemmas


@dataclass(frozen=True)
class TfidfWeights:
    """Document TF-IDF weights of content lemmas.

    Attributes:
        per_sentence: for each sentence given, its lemmas in the vocabulary mapped to their
            raw ``tf * idf`` weight in that sentence (tf = occurrences in the sentence).
        max_idf: the highest IDF in the vocabulary (that of the rarest kept lemma), to put
            weights on a 0-1 scale; 0 when the vocabulary is empty.
    """

    per_sentence: list[dict[str, float]]
    max_idf: float


def tfidf_weights(sentences: Sequence[Sentence], min_df: int = 2) -> TfidfWeights:
    """TF-IDF weights of each sentence's content lemmas, IDF fitted over all the sentences.

    Each sentence is one TF-IDF document: pass the whole document's, kept and dropped. Only
    lemmas used by at least ``min_df`` sentences are in the vocabulary; the others have no
    weight. Weights are raw ``tf * idf``, not length-normalised (see ``tfidf_salience``).
    """
    lemmas = [content_lemmas(sentence) for sentence in sentences]
    # Filtering by document frequency first leaves every IDF unchanged (it depends only on
    # a lemma's own frequency and the number of sentences), and unlike TfidfVectorizer's
    # min_df it cannot fail on a document too small to keep any lemma.
    frequency = Counter(lemma for sentence in lemmas for lemma in set(sentence))
    lemmas = [[lemma for lemma in sentence if frequency[lemma] >= min_df] for sentence in lemmas]
    if not any(lemmas):
        return TfidfWeights([{} for _ in sentences], 0.0)
    vectorizer = TfidfVectorizer(analyzer=_identity, norm=None)
    matrix = vectorizer.fit_transform(lemmas).tocsr()
    vocabulary = vectorizer.get_feature_names_out()
    per_sentence = [
        {
            str(vocabulary[column]): float(value)
            for column, value in zip(
                matrix.indices[matrix.indptr[row] : matrix.indptr[row + 1]],
                matrix.data[matrix.indptr[row] : matrix.indptr[row + 1]],
                strict=True,
            )
        }
        for row in range(matrix.shape[0])
    ]
    return TfidfWeights(per_sentence, float(vectorizer.idf_.max()))


def tfidf_salience(sentences: Sequence[Sentence], min_df: int = 2) -> np.ndarray:
    """Mean TF-IDF weight of each sentence's distinct content words; 0 when it has none.

    Weights come from ``tfidf_weights``: IDF over all the sentences given (pass the whole
    document's, kept and dropped), only lemmas used by at least ``min_df`` sentences, the
    others having no weight and not counting in the mean. Weights are raw ``tf * idf``, not
    length-normalised: with L2 normalisation the mean weight of a sentence would mostly
    reflect its length (about ``1 / sqrt(n)`` for n distinct words), not its words.
    """
    weights = tfidf_weights(sentences, min_df).per_sentence
    return np.array([sum(w.values()) / len(w) if w else 0.0 for w in weights], dtype=float)


def minmax(values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Scale to [0, 1]; when all values are equal nothing separates them, so all get 0.5."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    low, high = values.min(), values.max()
    if high - low < 1e-12:
        return np.full(values.shape, 0.5)
    return (values - low) / (high - low)


def centrality(embeddings: np.ndarray) -> np.ndarray:
    """Cosine similarity of each unit-length embedding to the centroid of all of them."""
    if len(embeddings) == 0:
        return np.zeros(0)
    centroid = embeddings.mean(axis=0)
    norm = np.linalg.norm(centroid)
    if norm < 1e-12:
        return np.zeros(len(embeddings))
    return embeddings @ (centroid / norm)


def mmr_order(
    relevance: np.ndarray, embeddings: np.ndarray, mmr_lambda: float
) -> list[tuple[int, float]]:
    """Every index, in the order MMR picks them, with the MMR score each had when picked.

    Each step picks the highest ``lambda * relevance - (1 - lambda) * redundancy``, where
    redundancy is the highest cosine similarity to an already picked sentence (0 for the
    first pick). Ties go to the earlier sentence.
    """
    remaining = list(range(len(relevance)))
    redundancy = np.zeros(len(relevance))
    order: list[tuple[int, float]] = []
    while remaining:
        scores = mmr_lambda * relevance[remaining] - (1 - mmr_lambda) * redundancy[remaining]
        best = int(np.argmax(scores))
        index = remaining.pop(best)
        order.append((index, float(scores[best])))
        redundancy = np.maximum(redundancy, embeddings @ embeddings[index])
    return order


# --- Demotion rules --------------------------------------------------------------------------


def is_meta_discourse(text: str) -> bool:
    """Whether the sentence talks about the document itself (see META_DISCOURSE_PATTERNS)."""
    return bool(_META_DISCOURSE.search(text))


def has_pronoun_subject(sentence: Sentence) -> bool:
    """Whether the subject of the root verb is a pronoun, or a noun owned by "its"/"their"."""
    if sentence.span is None:
        return False
    for child in sentence.span.root.children:
        if child.dep_ not in _SUBJECT_DEPS:
            continue
        if child.lower_ in SUBJECT_PRONOUNS:
            return True
        if any(c.dep_ == "poss" and c.lower_ in POSSESSIVE_PRONOUNS for c in child.children):
            return True
    return False


def flags_of(sentence: Sentence) -> tuple[str, ...]:
    flags = []
    if is_meta_discourse(sentence.text):
        flags.append(META_DISCOURSE)
    if has_pronoun_subject(sentence):
        flags.append(PRONOUN_SUBJECT)
    return tuple(flags)


# --- Ranking ---------------------------------------------------------------------------------


def rank_sentences(
    sentences: Sequence[Sentence],
    config: RankingConfig | None = None,
    encoder: Encoder | None = None,
) -> list[RankedSentence]:
    """Rank the kept sentences of each section, in section order and then MMR order.

    ``sentences`` must be the whole document's, kept and dropped (as segmentation returns
    them): dropped ones only count toward IDF. ``encoder`` defaults to MiniLM.

    Scores are normalised over all of a section's kept sentences. Then a meta-discourse
    sentence gets relevance 0 and is left out of MMR, ranked after every other sentence of
    its section (MMR score 0) so that it never makes another sentence look redundant; a
    pronoun-subject sentence has its relevance multiplied by ``config.pronoun_penalty``.
    """
    config = config or RankingConfig()
    encoder = encoder or encode
    salience = tfidf_salience(sentences, config.tfidf_min_df)

    kept = [i for i, sentence in enumerate(sentences) if sentence.keep]
    embeddings = encoder([sentences[i].text for i in kept])
    by_section: dict[int, list[int]] = {}
    for row, i in enumerate(kept):
        by_section.setdefault(sentences[i].section_index, []).append(row)

    ranked: list[RankedSentence] = []
    for section_index in sorted(by_section):
        rows = by_section[section_index]
        vectors = embeddings[rows]
        tfidf = salience[[kept[row] for row in rows]]
        central = centrality(vectors)
        tfidf_norm, central_norm = minmax(tfidf), minmax(central)
        relevance = config.tfidf_weight * tfidf_norm + (1 - config.tfidf_weight) * central_norm
        flags = [flags_of(sentences[kept[row]]) for row in rows]
        for j, sentence_flags in enumerate(flags):
            if META_DISCOURSE in sentence_flags:
                relevance[j] = 0.0
            elif PRONOUN_SUBJECT in sentence_flags:
                relevance[j] *= config.pronoun_penalty

        eligible = [j for j, f in enumerate(flags) if META_DISCOURSE not in f]
        order = [
            (eligible[i], score)
            for i, score in mmr_order(relevance[eligible], vectors[eligible], config.mmr_lambda)
        ]
        order += [(j, 0.0) for j, f in enumerate(flags) if META_DISCOURSE in f]
        for rank, (j, score) in enumerate(order, 1):
            ranked.append(
                RankedSentence(
                    sentence=sentences[kept[rows[j]]],
                    tfidf=float(tfidf[j]),
                    centrality=float(central[j]),
                    tfidf_norm=float(tfidf_norm[j]),
                    centrality_norm=float(central_norm[j]),
                    relevance=float(relevance[j]),
                    mmr_score=score,
                    mmr_rank=rank,
                    flags=flags[j],
                )
            )
    return ranked


# --- Allocation and selection ----------------------------------------------------------------


def allocate(counts: Sequence[int], n: int) -> list[int]:
    """Split ``n`` questions across sections with ``counts`` kept sentences each.

    Proportional to the counts, with at least 1 per section that has kept sentences and never
    more than a section has, rounded by largest remainder. Sections held at the minimum are
    set aside and the other seats are re-split among the rest, until every quota is at
    least 1. When ``n`` is smaller than the number of such sections, the
    ``n`` sections with the most kept sentences get 1 each. Ties go to the larger section,
    then the earlier one.
    """
    allocation = [0] * len(counts)
    eligible = [i for i, count in enumerate(counts) if count > 0]
    if n <= 0 or not eligible:
        return allocation
    if n >= sum(counts):
        return [max(count, 0) for count in counts]
    if n < len(eligible):
        for i in sorted(eligible, key=lambda i: (-counts[i], i))[:n]:
            allocation[i] = 1
        return allocation

    # Sections whose quota is below 1 get exactly 1 and leave the split. Their quota was
    # below the average seats-per-sentence ratio, so removing them only lowers that ratio
    # for the rest: it stays below 1 (n < sum(counts)), every quota stays below its section's
    # count, and with n >= len(eligible) some section always keeps a quota of at least 1.
    free = set(eligible)
    while True:
        seats = n - sum(allocation)
        weight = sum(counts[i] for i in free)
        quotas = {i: seats * counts[i] / weight for i in free}
        low = {i for i in free if quotas[i] < 1}
        if not low:
            break
        for i in low:
            allocation[i] = 1
        free -= low

    # Floors are at least 1, and a floor + 1 never passes the cap: quota < count.
    floors = {i: int(quotas[i]) for i in free}
    for i in free:
        allocation[i] = floors[i]
    leftover = seats - sum(floors.values())
    by_remainder = sorted(free, key=lambda i: (-(quotas[i] - floors[i]), -counts[i], i))
    for i in by_remainder[:leftover]:
        allocation[i] += 1
    return allocation


def _eligible_by_section(ranked: Sequence[RankedSentence]) -> dict[int, list[RankedSentence]]:
    """Each section's selectable sentences (not meta-discourse), in MMR order, sections in
    order."""
    eligible = [r for r in ranked if META_DISCOURSE not in r.flags]
    sections = sorted({r.sentence.section_index for r in eligible})
    per_section = {s: [r for r in eligible if r.sentence.section_index == s] for s in sections}
    for items in per_section.values():
        items.sort(key=lambda r: r.mmr_rank)
    return per_section


def section_quotas(ranked: Sequence[RankedSentence], n: int) -> dict[int, int]:
    """How many of ``n`` questions each section gets (``allocate`` over each section's
    selectable sentences), by section index."""
    per_section = _eligible_by_section(ranked)
    shares = allocate([len(items) for items in per_section.values()], n)
    return dict(zip(per_section, shares, strict=True))


def select(ranked: Sequence[RankedSentence], n: int) -> list[RankedSentence]:
    """The ``n`` sentences to ask about: each section's allocation, taken in MMR order.

    Meta-discourse sentences are never selected and do not count toward a section's share.
    Returned in section order, then MMR rank.
    """
    per_section = _eligible_by_section(ranked)
    quotas = section_quotas(ranked, n)
    return [r for s, items in per_section.items() for r in items[: quotas[s]]]

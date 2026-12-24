"""Tests for sentence ranking, on synthetic sentences and vectors only."""

import random

import numpy as np
import pytest

from mcqgen.ranking import (
    RankingConfig,
    allocate,
    centrality,
    content_lemmas,
    minmax,
    mmr_order,
    rank_sentences,
    select,
    tfidf_salience,
)
from mcqgen.schemas import Block, Document, ExtractionStats, Section, Sentence
from mcqgen.segmentation import segment_document


def make_document(*sections: list[str]) -> Document:
    """One section per list, one block per text."""
    return Document(
        source_path="synthetic.pdf",
        sections=[
            Section(
                title=f"Section {s}",
                first_page=1,
                last_page=1,
                blocks=[Block(text, page=1, section_index=s) for text in texts],
            )
            for s, texts in enumerate(sections)
        ],
        stats=ExtractionStats(),
    )


def sentences_of(*sections: list[str]) -> list[Sentence]:
    return segment_document(make_document(*sections))


def unit(*values: float) -> np.ndarray:
    vector = np.array(values, dtype=float)
    return vector / np.linalg.norm(vector)


def fake_encoder(texts: list[str]) -> np.ndarray:
    """Deterministic unit vectors from the text's letters: no model needed."""
    rows = []
    for text in texts:
        vector = np.zeros(26)
        for char in text.lower():
            if "a" <= char <= "z":
                vector[ord(char) - ord("a")] += 1
        rows.append(vector / np.linalg.norm(vector))
    return np.array(rows)


# --- TF-IDF ----------------------------------------------------------------------------------


def test_idf_is_computed_over_the_whole_document() -> None:
    # Within section 0, "enzyme" and "cell" each occur in two sentences; "cell" also occurs
    # in the other sections, "enzyme" nowhere else.
    sections = [
        [
            "The enzyme binds the substrate quickly.",
            "The cell binds the substrate quickly.",
            "An enzyme and a cell were studied together.",
        ],
        ["The cell divides during growth."],
        ["The cell membrane controls transport."],
    ]
    whole = tfidf_salience(sentences_of(*sections))
    assert whole[0] > whole[1]  # "enzyme" weighs more over the whole document

    section_only = tfidf_salience(sentences_of(sections[0]))
    assert section_only[0] == pytest.approx(section_only[1])  # IDF of one section ties them


def test_salience_is_the_mean_weight_of_content_words() -> None:
    # Stop words and punctuation add nothing: both sentences have the same content words.
    salience = tfidf_salience(
        sentences_of(["Enzymes bind substrates.", "The enzymes all bind to the substrates!"])
    )
    assert salience[0] > 0
    assert salience[0] == pytest.approx(salience[1])


def test_dropped_sentences_count_toward_idf() -> None:
    kept = [
        "The enzyme reacts with water quickly.",
        "The protein reacts with water quickly.",
        "An enzyme and a protein were compared.",
    ]
    alone = tfidf_salience(sentences_of(kept))
    assert alone[0] == pytest.approx(alone[1])
    sentences = sentences_of([*kept, "Enzyme"])
    assert not sentences[3].keep  # a dropped title...
    salience = tfidf_salience(sentences)
    assert salience[0] < salience[1]  # ...still makes "enzyme" more common than "protein"


def test_a_word_in_a_single_sentence_has_no_weight() -> None:
    salience = tfidf_salience(
        sentences_of(
            [
                "The enzyme binds the substrate.",
                "The enzyme binds the substrate tightly.",  # "tightly" occurs only here
                "The enzyme binds the substrate.",
            ]
        )
    )
    assert salience == pytest.approx([salience[0]] * 3)
    assert salience[0] > 0


def test_a_number_has_no_weight() -> None:
    texts = [
        "The enzyme binds 42 substrates.",
        "The enzyme binds 42 substrates.",  # "42" occurs twice, but is a number
        "The enzyme binds substrates.",
    ]
    assert tfidf_salience(sentences_of(texts)) == pytest.approx(
        [tfidf_salience(sentences_of(texts))[2]] * 3
    )
    [sentence] = sentences_of(["The cell has 3 parts and three layers in 2024."])
    assert content_lemmas(sentence) == ["cell", "part", "layer"]


def test_short_lemmas_are_not_content_words() -> None:
    [sentence] = sentences_of(["The xi value of each pH test is stored."])
    assert content_lemmas(sentence) == ["value", "test", "store"]


def test_sentence_without_shared_content_words_has_zero_salience() -> None:
    salience = tfidf_salience(
        sentences_of(["Enzymes bind substrates.", "Enzymes bind substrates.", "Plants grow."])
    )
    assert salience[2] == 0
    assert tfidf_salience(sentences_of(["Plants grow toward light."])) == pytest.approx([0])


# --- Normalisation and centrality ------------------------------------------------------------


def test_minmax() -> None:
    assert minmax([2.0, 4.0, 6.0]) == pytest.approx([0.0, 0.5, 1.0])
    assert minmax([-1.0, 3.0]) == pytest.approx([0.0, 1.0])


def test_minmax_of_equal_values_is_the_midpoint() -> None:
    assert minmax([3.0, 3.0]) == pytest.approx([0.5, 0.5])
    assert minmax([]).size == 0


def test_centrality_is_highest_for_the_most_typical_vector() -> None:
    vectors = np.array([unit(1, 0), unit(1, 1), unit(0, 1)])
    scores = centrality(vectors)
    assert scores.argmax() == 1
    assert scores[0] == pytest.approx(scores[2])


# --- MMR -------------------------------------------------------------------------------------


def test_mmr_skips_a_near_duplicate_of_a_chosen_sentence() -> None:
    vectors = np.array([unit(1, 0, 0), unit(0.99, 0.14, 0), unit(0, 1, 0)])
    relevance = np.array([1.0, 0.95, 0.6])
    order = [index for index, _ in mmr_order(relevance, vectors, mmr_lambda=0.7)]
    assert order == [0, 2, 1]  # the near-copy of the first pick drops behind


def test_mmr_with_lambda_one_ranks_by_relevance() -> None:
    vectors = np.array([unit(1, 0, 0), unit(0.99, 0.14, 0), unit(0, 1, 0)])
    order = [i for i, _ in mmr_order(np.array([1.0, 0.95, 0.6]), vectors, mmr_lambda=1.0)]
    assert order == [0, 1, 2]


# --- Allocation ------------------------------------------------------------------------------


def test_allocation_is_proportional() -> None:
    assert allocate([10, 20, 30], 6) == [1, 2, 3]


def test_allocation_rounds_by_largest_remainder() -> None:
    # Quotas 3.5, 2.1, 1.4: floors give 6, the last seat goes to the largest remainder.
    assert allocate([5, 3, 2], 7) == [4, 2, 1]


def test_allocation_gives_each_section_at_least_one() -> None:
    # Quotas 0.1, 0.1, 9.8: the small sections get 1 each, the rest is re-split.
    assert allocate([1, 1, 98], 10) == [1, 1, 8]


def test_allocation_skips_sections_without_kept_sentences() -> None:
    assert allocate([0, 4, 4], 4) == [0, 2, 2]


def test_allocation_never_exceeds_what_a_section_has() -> None:
    assert allocate([2, 3], 10) == [2, 3]
    assert allocate([1, 9], 5) == [1, 4]


def test_allocation_with_fewer_questions_than_sections() -> None:
    # The two sections with the most kept sentences get one each; ties go to the earlier.
    assert allocate([5, 9, 0, 9, 2], 2) == [0, 1, 0, 1, 0]
    assert allocate([3, 7, 5], 1) == [0, 1, 0]
    assert allocate([3, 7, 5], 0) == [0, 0, 0]


def test_allocation_invariants_on_random_inputs() -> None:
    rng = random.Random(0)
    for _ in range(2000):
        counts = [rng.choice([0, 1, 2, 3, 5, 8, 40]) for _ in range(rng.randint(1, 8))]
        n = rng.randint(0, 60)
        allocation = allocate(counts, n)
        eligible = sum(count > 0 for count in counts)
        assert sum(allocation) == min(n, sum(counts))
        assert all(0 <= a <= c for a, c in zip(allocation, counts, strict=True))
        if n >= eligible:
            assert all(a >= 1 for a, c in zip(allocation, counts, strict=True) if c > 0)


# --- Ranking and selection -------------------------------------------------------------------


SECTIONS = [
    [
        "Enzymes speed up chemical reactions in living cells.",
        "Enzymes",  # dropped: too short
        "Each enzyme binds one specific substrate at its active site.",
        "Temperature changes the rate at which enzymes work.",
    ],
    [
        "Photosynthesis turns light energy into chemical energy.",
        "Chlorophyll absorbs mostly red and blue light.",
    ],
]


def test_rank_sentences_scores_kept_sentences_per_section() -> None:
    sentences = sentences_of(*SECTIONS)
    config = RankingConfig(tfidf_weight=0.3, mmr_lambda=0.7)
    ranked = rank_sentences(sentences, config, encoder=fake_encoder)

    assert len(ranked) == sum(s.keep for s in sentences) == 5
    assert [r.sentence.section_index for r in ranked] == [0, 0, 0, 1, 1]
    assert [r.mmr_rank for r in ranked] == [1, 2, 3, 1, 2]
    for r in ranked:
        assert r.sentence.keep
        assert r.relevance == pytest.approx(0.3 * r.tfidf_norm + 0.7 * r.centrality_norm)
    first = ranked[0]
    assert first.relevance == max(r.relevance for r in ranked[:3])  # MMR starts at the top
    assert first.mmr_score == pytest.approx(0.7 * first.relevance)


def test_select_takes_each_sections_share_in_mmr_order() -> None:
    ranked = rank_sentences(sentences_of(*SECTIONS), encoder=fake_encoder)
    chosen = select(ranked, 3)
    assert [(r.sentence.section_index, r.mmr_rank) for r in chosen] == [(0, 1), (0, 2), (1, 1)]
    assert len(select(ranked, 1)) == 1
    assert select(ranked, 1)[0].sentence.section_index == 0  # the larger section

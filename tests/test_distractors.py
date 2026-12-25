"""Tests for distractor generation on synthetic data, with a fake embedder, parse and
WordNet."""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mcqgen.distractors import (
    ACRONYM,
    GENERATED,
    IN_QUESTION,
    INSUFFICIENT_DISTRACTORS,
    LEMMA_OVERLAP,
    LENGTH_MISMATCH,
    NOT_SELECTED,
    NOT_WORD_LIKE,
    POOL,
    SAME_HEAD,
    SYNONYM,
    TOO_DISSIMILAR,
    TOO_SIMILAR,
    DistractorConfig,
    TextInfo,
    build_mcqs,
    document_word_check,
    is_acronym,
    length_mismatch,
    mmr_select,
    numeric_variants,
    safety_rejection,
    spacy_analysis,
    unique_candidates,
)
from mcqgen.schemas import AnswerSpan, FilterResult, GeneratedQuestion, Sentence

ROOT = Path(__file__).resolve().parents[1]
CONFIG = DistractorConfig()


def fake_analysis(texts: list[str]) -> list[TextInfo]:
    """Lemmas: lowercased words of 3+ letters, a final "s" dropped ("rules" -> "rule"); the
    head is the last lemma."""
    infos = []
    for text in texts:
        found = re.findall(r"[A-Za-z]{3,}", text)
        lemmas = [w.lower().removesuffix("s") for w in found]
        infos.append(
            TextInfo(
                lemmas=frozenset(lemmas),
                content_words=tuple(found),
                head=lemmas[-1] if lemmas else None,
                alpha_words=tuple(re.findall(r"[A-Za-z]+", text)),
            )
        )
    return infos


def everything_known(word: str) -> bool:
    return True


SYNSETS = {"car": {"car.n.01"}, "automobile": {"car.n.01"}}


def fake_synsets(text: str) -> set[str]:
    return SYNSETS.get(text.lower(), set())


def fake_embedder(vectors: dict[str, list[float]]):
    calls: list[list[str]] = []

    def embed(texts: list[str]) -> np.ndarray:
        calls.append(list(texts))
        return np.array([vectors[text] for text in texts], dtype=float)

    embed.calls = calls  # type: ignore[attr-defined]
    return embed


def at(similarity: float, *, side: float = 1.0) -> list[float]:
    """A unit vector at the given cosine similarity to the answer vector [1, 0, 0]."""
    return [similarity, side * float(np.sqrt(1 - similarity**2)), 0.0]


def result(question: str, answer: str, answer_type: str = "CONCEPT") -> FilterResult:
    sentence_text = f"In this text, {answer} matters."
    start = sentence_text.index(answer)
    span = AnswerSpan(answer, start, start + len(answer), answer_type, "noun_chunk", 1.0)
    sentence = Sentence(
        sentence_text, section_index=2, page=7, block_index=0, position=0, keep=True
    )
    generated = GeneratedQuestion(question, span, sentence_text, start, sentence)
    return FilterResult(generated, accepted=True)


def run(results, pool, vectors, config=CONFIG):
    return build_mcqs(
        results,
        pool,
        fake_embedder(vectors),
        fake_analysis,
        fake_synsets,
        everything_known,
        config,
    )


# --- Safety filters --------------------------------------------------------------------------


def reject(candidate: str, answer: str = "rules", question: str = "What guides the parser?"):
    info = dict(zip([candidate, answer], fake_analysis([candidate, answer]), strict=True))
    return safety_rejection(
        candidate, answer, question, info, fake_synsets, everything_known, CONFIG
    )


def test_lemma_overlap_either_way() -> None:
    assert reject("predefined rules") == LEMMA_OVERLAP  # all of the answer's lemmas
    assert reject("rules", answer="predefined rules") == LEMMA_OVERLAP  # all of the candidate's
    assert reject("rules engine", answer="predefined rules") is None  # half: only a hint


def test_synonym() -> None:
    assert reject("automobile", answer="car") == SYNONYM
    assert reject("bicycle", answer="car") is None


def test_in_question() -> None:
    assert reject("parser") == IN_QUESTION
    assert reject("PARSER") == IN_QUESTION
    assert reject("parse") is None  # whole words only


@pytest.mark.parametrize(
    ("candidate", "answer", "mismatch"),
    [
        ("alpha beta", "gamma", False),  # 2 vs 1: double, not more
        ("alpha beta delta", "gamma", True),  # 3 vs 1: more than double
        ("a b c d", "e f", False),  # gap 2, ratio 2
        ("a b c d e", "f g", True),  # gap 3
        ("a b c d e f", "g h i j", False),  # gap 2, ratio 1.5
        ("a b c d e f g", "h i j k", True),  # gap 3
    ],
)
def test_length_mismatch(candidate: str, answer: str, mismatch: bool) -> None:
    assert length_mismatch(candidate, answer, CONFIG) is mismatch
    assert length_mismatch(answer, candidate, CONFIG) is mismatch


def test_length_limits_are_configurable() -> None:
    loose = DistractorConfig(max_word_gap=5, max_word_ratio=5.0)
    assert length_mismatch("alpha beta delta", "gamma", loose) is False


def test_length_mismatch_is_reported_by_the_safety_check() -> None:
    assert reject("very long winded grammar specification") == LENGTH_MISMATCH


def test_unique_candidates_drops_the_answer_and_repeats() -> None:
    texts = ["Grammar", "grammar ", "Rules", "lexicon", "  ", "Lexicon"]
    assert unique_candidates(texts, "rules") == ["Grammar", "lexicon"]


def real_reject(
    candidate: str,
    answer: str,
    question: str = "What is reported in the paper?",
    word_counts: dict[str, int] | None = None,
    answer_type: str = "CONCEPT",
) -> str | None:
    """safety_rejection with the spaCy parse, WordNet and segmentation's known-word check."""
    info = dict(zip([candidate, answer], spacy_analysis([candidate, answer]), strict=True))
    return safety_rejection(
        candidate,
        answer,
        question,
        info,
        fake_synsets,
        document_word_check(word_counts),
        CONFIG,
        answer_type,
    )


@pytest.mark.parametrize(
    ("candidate", "answer"),
    [
        ("L-OCR task", "LATEX Optical Character Recognition"),
        ("L-OCR", "LATEX Optical Character Recognition"),
        ("LATEX Optical Character Recognition", "L-OCR task"),  # either way round
        ("CNN", "convolutional neural network"),
        ("convolutional neural network", "cnn"),
        ("T.S.R. models", "Table Structure Recognition"),
    ],
)
def test_acronym(candidate: str, answer: str) -> None:
    assert real_reject(candidate, answer) == ACRONYM


@pytest.mark.parametrize(
    ("short", "long_words", "expected"),
    [
        ("CNN", ["convolutional", "neural", "network"], True),
        ("L-OCR task", ["LATEX", "Optical", "Character", "Recognition"], True),
        ("OCR tasks", ["Optical", "Character", "Recognition"], True),
        ("RNN", ["convolutional", "neural", "network"], False),
        ("C", ["convolutional"], False),  # one content word is no acronym
        ("CN network", ["convolutional", "neural", "network"], False),
    ],
)
def test_is_acronym(short: str, long_words: list[str], expected: bool) -> None:
    assert is_acronym(short, long_words) is expected


@pytest.mark.parametrize(
    ("candidate", "answer"),
    [
        ("striking difference", "significant difference"),
        ("new dataset", "ACT dataset"),
    ],
)
def test_same_head(candidate: str, answer: str) -> None:
    assert real_reject(candidate, answer) == SAME_HEAD


def test_same_generic_head_is_kept() -> None:
    assert real_reject("table recognition task", "ICDAR 2013 table competition task") is None


def test_different_heads_are_kept() -> None:
    assert real_reject("experimental results", "significant difference") is None


@pytest.mark.parametrize("candidate", ["ones", "εls", "yLS"])
def test_not_word_like(candidate: str) -> None:
    assert real_reject(candidate, "structure") == NOT_WORD_LIKE


def test_word_used_twice_in_the_document_is_known() -> None:
    assert real_reject("yLS", "structure", word_counts={"yls": 1}) == NOT_WORD_LIKE
    assert real_reject("yLS", "structure", word_counts={"yls": 2}) is None


def test_mostly_known_phrase_is_word_like() -> None:
    # 3 of 4 alphabetic words known: segmentation's 0.75 share.
    assert real_reject("PGRT model output scores", "structure recognition tool") is None


def test_numeric_candidates_skip_the_word_check() -> None:
    assert real_reject("1905", "1903", answer_type="DATE") is None
    assert real_reject("1905", "1903") == NOT_WORD_LIKE


def test_not_word_like_with_the_fake_analysis() -> None:
    assert reject("of", answer="grammar") == NOT_WORD_LIKE  # no content lemma


# --- Similarity band and MMR -----------------------------------------------------------------


def test_similarity_band() -> None:
    pool = {"CONCEPT": ["enzyme", "far", "close", "fair one", "fair two", "fair three"]}
    vectors = {
        "enzyme": [1.0, 0.0, 0.0],
        "far": at(0.1),
        "close": at(0.9),
        "fair one": at(0.5),
        "fair two": at(0.4, side=-1.0),
        "fair three": [0.3, 0.0, float(np.sqrt(1 - 0.09))],
    }

    [outcome] = run([result("What speeds up the reaction?", "enzyme")], pool, vectors)

    reasons = {v.text: v.reason for v in outcome.candidates}
    assert reasons == {
        "far": TOO_DISSIMILAR,
        "close": TOO_SIMILAR,
        "fair one": None,
        "fair two": None,
        "fair three": None,
    }
    assert outcome.mcq is not None
    assert {d.text for d in outcome.mcq.distractors} == {"fair one", "fair two", "fair three"}
    assert all(d.source == POOL for d in outcome.mcq.distractors)
    assert outcome.mcq.distractors[0].similarity == pytest.approx(0.5)


def test_band_is_configurable() -> None:
    pool = {"CONCEPT": ["close"]}
    vectors = {"enzyme": [1.0, 0.0, 0.0], "close": at(0.9)}
    config = DistractorConfig(count=1, max_similarity=0.95)

    [outcome] = run([result("What speeds up the reaction?", "enzyme")], pool, vectors, config)

    assert outcome.mcq is not None and outcome.candidates[0].reason is None


def test_mmr_does_not_choose_two_near_identical_candidates() -> None:
    pool = {"CONCEPT": ["twin one", "twin two", "other one", "other two"]}
    vectors = {
        "enzyme": [1.0, 0.0, 0.0],
        "twin one": at(0.6),
        "twin two": [0.6, 0.79, 0.1],  # almost the same direction as "twin one"
        "other one": [0.45, 0.0, 0.89],
        "other two": [0.4, -0.9, 0.0],
    }

    [outcome] = run([result("What speeds up the reaction?", "enzyme")], pool, vectors)

    chosen = [d.text for d in outcome.mcq.distractors]
    assert chosen[0] in {"twin one", "twin two"}  # the most similar goes first
    assert not {"twin one", "twin two"} <= set(chosen)
    assert sum(v.reason == NOT_SELECTED for v in outcome.candidates) == 1


def test_mmr_select_with_lambda_one_ranks_by_relevance() -> None:
    vectors = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    relevance = np.array([0.6, 0.59, 0.3])

    assert mmr_select(relevance, vectors, 2, lam=1.0) == [0, 1]
    assert mmr_select(relevance, vectors, 2, lam=0.7) == [0, 2]
    assert mmr_select(relevance[:0], vectors[:0], 3, lam=0.7) == []


# --- Numeric distractors ---------------------------------------------------------------------


def check_variants(answer: str, answer_type: str, pattern: str) -> list[str]:
    variants = numeric_variants(answer, answer_type)
    assert len(variants) >= 3
    assert answer not in variants
    assert len({v.lower() for v in variants}) == len(variants)
    for variant in variants:
        assert re.fullmatch(pattern, variant), variant
    return variants


def test_percent_keeps_decimals_sign_and_range() -> None:
    variants = check_variants("49.69%", "PERCENT", r"\d{2}\.\d{2}%")
    assert all(0 < float(v[:-1]) <= 100 for v in variants)


def test_percent_close_to_100_stays_at_most_100() -> None:
    variants = check_variants("97%", "PERCENT", r"\d+%")
    assert all(int(v[:-1]) <= 100 for v in variants)


def test_money_keeps_currency_unit_and_decimals() -> None:
    check_variants("$2.5 million", "MONEY", r"\$\d\.\d million")


def test_thousands_separator_is_kept() -> None:
    variants = check_variants("1,500 images", "CARDINAL", r"(?:\d{1,3}(?:,\d{3})+|\d{1,3}) images")
    assert all(int(v.split()[0].replace(",", "")) > 0 for v in variants)
    assert any("," in v for v in variants)


def test_small_counts_move_by_one_and_stay_positive() -> None:
    variants = check_variants("2 layers", "CARDINAL", r"\d layers")
    assert all(1 <= int(v.split()[0]) <= 5 for v in variants)


def test_years_move_by_a_few_years() -> None:
    variants = check_variants("1903", "DATE", r"\d{4}")
    assert all(1893 <= int(v) <= 1913 for v in variants)


def test_date_changes_the_year_not_the_day() -> None:
    check_variants("February 7, 2016", "DATE", r"February 7, \d{4}")
    check_variants("the 1990s", "DATE", r"the \d{3}0s")


def test_number_words() -> None:
    variants = check_variants("Three", "CARDINAL", r"[A-Z][a-z]+")
    assert "Four" in variants or "Two" in variants


def test_no_number_gives_no_variant() -> None:
    assert numeric_variants("last spring", "DATE") == []


def test_variants_are_reproducible() -> None:
    assert numeric_variants("150", "CARDINAL", "1") == numeric_variants("150", "CARDINAL", "1")


def test_numeric_answer_is_completed_with_generated_values() -> None:
    pool = {"PERCENT": ["53.27%", "12%"]}
    vectors = {"49.69%": [1.0, 0.0, 0.0], "53.27%": at(0.6), "12%": at(0.5, side=-1.0)}
    vectors |= {v: at(0.55) for v in numeric_variants("49.69%", "PERCENT", "0")}

    [outcome] = run([result("What share was correct?", "49.69%", "PERCENT")], pool, vectors)

    sources = [d.source for d in outcome.mcq.distractors]
    assert sources == [POOL, POOL, GENERATED]
    generated = outcome.mcq.distractors[-1].text
    assert re.fullmatch(r"\d{2}\.\d{2}%", generated) and generated not in {"49.69%", "53.27%"}


def test_generated_values_skip_those_in_the_question() -> None:
    variants = numeric_variants("1903", "DATE", "0")
    question = f"Between {variants[0]} and when was the prize won?"
    vectors = {"1903": [1.0, 0.0, 0.0]} | {v: at(0.5) for v in variants}

    [outcome] = run([result(question, "1903", "DATE")], {}, vectors)

    chosen = [d.text for d in outcome.mcq.distractors]
    assert variants[0] not in chosen and len(chosen) == 3


# --- Dropping and the MCQ --------------------------------------------------------------------


def test_insufficient_distractors_drops_the_question() -> None:
    pool = {"CONCEPT": ["fair one", "far"], "PERSON": ["Ada", "Bob", "Cy"]}
    vectors = {"enzyme": [1.0, 0.0, 0.0], "fair one": at(0.5), "far": at(0.0)}

    [outcome] = run([result("What speeds up the reaction?", "enzyme")], pool, vectors)

    assert outcome.mcq is None
    assert outcome.reason == INSUFFICIENT_DISTRACTORS
    assert {v.text: v.reason for v in outcome.candidates} == {
        "fair one": None,
        "far": TOO_DISSIMILAR,
    }


def test_non_numeric_answers_get_no_generated_values() -> None:
    [outcome] = run([result("Who wrote it in the year?", "Ada 2", "PERSON")], {}, {"Ada 2": [1, 0]})
    assert outcome.reason == INSUFFICIENT_DISTRACTORS


def test_rejected_results_are_skipped_and_texts_embedded_once() -> None:
    pool = {"CONCEPT": ["fair one", "fair two", "fair three"]}
    vectors = {
        "enzyme": [1.0, 0.0, 0.0],
        "fair one": at(0.5),
        "fair two": at(0.4, side=-1.0),
        "fair three": [0.3, 0.0, float(np.sqrt(0.91))],
        "catalyst": [0.9, 0.1, 0.0],
    }
    rejected = result("What is it?", "catalyst")
    rejected.accepted = False
    embed = fake_embedder(vectors)

    outcomes = build_mcqs(
        [result("What speeds up the reaction?", "enzyme"), rejected],
        pool,
        embed,
        fake_analysis,
        fake_synsets,
        everything_known,
    )

    assert len(outcomes) == 1
    embedded = [t for call in embed.calls for t in call]
    assert sorted(embedded) == sorted(set(embedded))


def test_mcq_fields_and_shuffle() -> None:
    pool = {"CONCEPT": ["fair one", "fair two", "fair three"]}
    vectors = {
        "enzyme": [1.0, 0.0, 0.0],
        "fair one": at(0.5),
        "fair two": at(0.4, side=-1.0),
        "fair three": [0.3, 0.0, float(np.sqrt(0.91))],
    }
    item = result("What speeds up the reaction?", "enzyme")

    [first] = run([item], pool, vectors)
    [again] = run([item], pool, vectors)
    mcq = first.mcq

    assert mcq.question == "What speeds up the reaction?"
    assert mcq.options[mcq.correct_index] == "enzyme"
    assert sorted(mcq.options) == sorted(["enzyme", "fair one", "fair two", "fair three"])
    assert (mcq.page, mcq.section_index) == (7, 2)
    assert mcq.sentence == "In this text, enzyme matters."
    assert again.mcq.options == mcq.options  # fixed seed

    shuffles = set()
    for seed in range(20):
        [outcome] = run([item], pool, vectors, DistractorConfig(seed=seed))
        shuffles.add(tuple(outcome.mcq.options))
        assert outcome.mcq.options[outcome.mcq.correct_index] == "enzyme"
    assert len(shuffles) > 1


def test_importing_distractors_does_not_import_heavy_libraries() -> None:
    # torch is not checked: spaCy (through answers.py) already imports it.
    code = (
        "import sys, mcqgen.distractors; "
        "print('transformers' in sys.modules, 'nltk' in sys.modules)"
    )
    output = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT
    )
    assert output.stdout.split() == ["False", "False"]

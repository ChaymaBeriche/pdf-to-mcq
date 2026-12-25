"""Tests for answer extraction, on synthetic sentences parsed by segmentation."""

import pytest

from mcqgen.answers import (
    ANSWER_LEAK,
    BROKEN_SPAN,
    CONCEPT,
    DEFINITION_SUBJECT,
    FEW_DISTRACTORS,
    GENERIC_NOUN,
    NER,
    NOUN_CHUNK,
    PRONOUN,
    REPEATED_IN_SENTENCE,
    TOO_FEW_LETTERS,
    AnswerConfig,
    Candidate,
    build_pool,
    candidates_of,
    definition_subject,
    extract_answers,
    other_entries,
    rejection_reason,
    score_candidates,
    shared_lemmas,
    shares_most_lemmas,
    stem,
    trim,
)
from mcqgen.ranking import tfidf_salience, tfidf_weights
from mcqgen.schemas import Block, Document, ExtractionStats, RankedSentence, Section, Sentence
from mcqgen.segmentation import segment_document


def parse(*texts: str) -> list[Sentence]:
    """One block per text, all in one section."""
    document = Document(
        source_path="synthetic.pdf",
        sections=[
            Section(
                title="Section",
                first_page=1,
                last_page=1,
                blocks=[Block(text, page=1, section_index=0) for text in texts],
            )
        ],
        stats=ExtractionStats(),
    )
    return segment_document(document)


def one(text: str) -> Sentence:
    [sentence] = parse(text)
    return sentence


def token_span(sentence: Sentence, text: str):
    """The span of the sentence's tokens whose text is ``text``."""
    assert sentence.span is not None
    start = sentence.span.start_char + sentence.text.index(text)
    span = sentence.span.doc.char_span(start, start + len(text))
    assert span is not None, text
    return span


def ranked(sentence: Sentence) -> RankedSentence:
    return RankedSentence(sentence, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1)


BIG_POOL = {
    CONCEPT: ["alpha", "beta", "gamma", "delta"],
    "PERSON": ["Ada Lovelace", "Alan Turing", "Grace Hopper", "Edsger Dijkstra"],
}


# --- Candidates ------------------------------------------------------------------------------


def test_entity_is_preferred_over_an_overlapping_noun_chunk() -> None:
    sentence = one("The French physicist Marie Curie discovered radium in Paris.")
    found = candidates_of(sentence)
    by_text = {c.text: c for c in found}
    assert by_text["Marie Curie"].source == NER
    assert by_text["Marie Curie"].answer_type == "PERSON"
    assert "French physicist Marie Curie" not in by_text  # the noun chunk lost to the entity
    entities = [c for c in found if c.source == NER]
    for chunk in (c for c in found if c.source == NOUN_CHUNK):
        assert all(
            chunk.span.end <= e.span.start or e.span.end <= chunk.span.start for e in entities
        )
    assert by_text["radium"].answer_type == CONCEPT


def test_leading_determiners_and_possessives_are_trimmed() -> None:
    sentence = one("The enzyme binds their substrate inside a living cell.")
    texts = [c.text for c in candidates_of(sentence)]
    assert texts == ["enzyme", "substrate", "living cell"]
    assert trim(token_span(sentence, "their substrate")).text == "substrate"


def test_offsets_point_into_the_sentence_text() -> None:
    [sentence] = parse("   The enzyme binds their substrate inside a living cell.")
    weights = {}
    for answer in score_candidates(sentence, candidates_of(sentence), weights, 1.0, BIG_POOL):
        assert sentence.text[answer.start : answer.end] == answer.text


def test_pronoun_and_lone_generic_noun_are_rejected() -> None:
    sentence = one("It improves the method on noisy speech recordings.")
    assert rejection_reason(token_span(sentence, "It"), CONCEPT, sentence) == PRONOUN
    assert rejection_reason(trim(token_span(sentence, "the method")), CONCEPT, sentence) == (
        GENERIC_NOUN
    )
    assert [c.text for c in candidates_of(sentence)] == ["noisy speech recordings"]


def test_generic_noun_with_a_modifier_is_kept() -> None:
    sentence = one("Engineers often use the gradient descent method on large networks.")
    assert "gradient descent method" in [c.text for c in candidates_of(sentence)]


def test_text_occurring_twice_in_the_sentence_is_rejected() -> None:
    sentence = one("The enzyme binds a substrate, and the substrate then changes shape.")
    first = token_span(sentence, "substrate")
    assert rejection_reason(first, CONCEPT, sentence) == REPEATED_IN_SENTENCE
    assert "substrate" not in [c.text for c in candidates_of(sentence)]


def test_answer_leak_through_a_shared_word() -> None:
    sentence = one(
        "TableBank (TB): TableBank model recognizes the structure from the table images."
    )
    assert rejection_reason(token_span(sentence, "TableBank model"), CONCEPT, sentence) == (
        ANSWER_LEAK
    )


def test_answer_leak_through_another_form_of_the_same_lemma() -> None:
    sentence = one(
        "Prior knowledge lets us concentrate on the region where q lies, ignoring regions "
        "where it is unlikely."
    )
    assert rejection_reason(token_span(sentence, "region"), CONCEPT, sentence) == ANSWER_LEAK
    assert "region" not in [c.text for c in candidates_of(sentence)]


def test_shared_generic_noun_is_not_a_leak() -> None:
    sentence = one("The TSR task differs from the L-OCR task in several important ways.")
    assert rejection_reason(token_span(sentence, "TSR task"), CONCEPT, sentence) is None
    # spaCy tags "TSR" ORG, so the entity replaces that chunk; the other one stays.
    assert "L-OCR task" in [c.text for c in candidates_of(sentence)]


def test_repetition_ignores_case() -> None:
    sentence = one("Rule learning builds a rule from labelled examples.")
    assert rejection_reason(token_span(sentence, "Rule"), CONCEPT, sentence) == (
        REPEATED_IN_SENTENCE
    )


def test_short_acronym_appearing_twice_is_caught_by_the_exact_text_check() -> None:
    sentence = one("We report TB performance on the ACT dataset because TB was trained elsewhere.")
    # "tb" is under 3 characters, so not a content lemma: only the exact-text check sees it.
    assert rejection_reason(token_span(sentence, "TB"), "ORG", sentence) == REPEATED_IN_SENTENCE


def test_half_of_the_lemmas_reappearing_is_kept() -> None:
    sentence = one(
        "Early works used sets of predefined rules and predefined parameters to recognize tables."
    )
    assert rejection_reason(token_span(sentence, "predefined rules"), CONCEPT, sentence) is None


def test_a_third_of_the_lemmas_reappearing_is_kept() -> None:
    sentence = one(
        "We classify the symbols into Alpha-Numeric Tokens and LATEX Tokens for the analysis."
    )
    span = token_span(sentence, "Alpha-Numeric Tokens")
    assert rejection_reason(span, CONCEPT, sentence) is None


def test_candidate_with_fewer_than_two_letters_is_rejected() -> None:
    sentence = one("Engineers project X onto CNN features with PCA in 2016.")
    assert rejection_reason(token_span(sentence, "X"), CONCEPT, sentence) == TOO_FEW_LETTERS
    assert rejection_reason(token_span(sentence, "PCA"), CONCEPT, sentence) is None
    assert rejection_reason(token_span(sentence, "CNN"), "ORG", sentence) is None
    assert rejection_reason(token_span(sentence, "2016"), "DATE", sentence) is None
    assert rejection_reason(token_span(sentence, "2016"), CONCEPT, sentence) == TOO_FEW_LETTERS


def test_span_cutting_a_bracket_or_a_hyphenated_word_is_rejected() -> None:
    sentence = one("The task splits into three sub-tasks (ii) table recognition and parsing.")
    assert rejection_reason(token_span(sentence, "three sub"), CONCEPT, sentence) == BROKEN_SPAN
    assert rejection_reason(token_span(sentence, "ii) table"), CONCEPT, sentence) == BROKEN_SPAN


def test_candidate_covering_most_of_the_sentence_is_rejected() -> None:
    sentence = one("Large pretrained language models generalise.")
    assert "Large pretrained language models" not in [c.text for c in candidates_of(sentence)]


# --- Scoring ---------------------------------------------------------------------------------


def test_definition_subject_wins() -> None:
    sentence = one("Photosynthesis is the synthesis of sugars from light energy.")
    assert definition_subject(sentence) is not None
    # Even with every other candidate at the highest TF-IDF weight. spaCy tags
    # "Photosynthesis" ORG: the pool gets enough ORG entries to leave the penalty out.
    weights = {"synthesis": 9.0, "sugar": 9.0, "light": 9.0, "energy": 9.0}
    pool = {**BIG_POOL, "ORG": ["UNESCO", "NASA", "CERN"]}
    scored = score_candidates(sentence, candidates_of(sentence), weights, 9.0, pool)
    assert scored[0].text == "Photosynthesis"
    assert scored[0].reasons == (DEFINITION_SUBJECT,)
    assert scored[0].score == AnswerConfig().definition_score
    assert all(answer.score <= 1.0 for answer in scored[1:])


def test_a_sentence_that_is_not_a_definition_has_no_definition_subject() -> None:
    assert definition_subject(one("Plants turn light energy into sugars.")) is None
    assert definition_subject(one("The leaf is green in summer.")) is None  # no attribute


def test_concept_scores_by_mean_tfidf_weight_of_its_lemmas() -> None:
    sentence = one("Plants turn light energy into sugars.")
    weights = {"light": 4.0, "energy": 2.0, "sugar": 1.0}
    scored = {
        a.text: a
        for a in score_candidates(sentence, candidates_of(sentence), weights, 4.0, BIG_POOL)
    }
    assert scored["light energy"].score == pytest.approx((1.0 + 0.5) / 2)
    assert scored["sugars"].score == pytest.approx(0.25)
    assert scored["Plants"].score == 0.0  # outside the vocabulary


def test_numeric_entities_score_below_other_entities() -> None:
    sentence = one("Marie Curie won the prize in 1911.")
    pool = {"PERSON": BIG_POOL["PERSON"], "DATE": ["1900", "1920", "1930"]}
    scored = {a.text: a for a in score_candidates(sentence, candidates_of(sentence), {}, 1.0, pool)}
    config = AnswerConfig()
    assert scored["Marie Curie"].score == config.entity_score
    assert scored["1911"].score == config.numeric_entity_score
    assert config.numeric_entity_score < config.entity_score


def test_few_distractors_penalty() -> None:
    sentence = one("Marie Curie discovered radium in her laboratory.")
    found = candidates_of(sentence)
    config = AnswerConfig(few_distractors_penalty=0.3)

    def person_score(pool: dict[str, list[str]]):
        answers = score_candidates(sentence, found, {}, 1.0, pool, config)
        return next(a for a in answers if a.text == "Marie Curie")

    # Marie Curie itself (any case) does not count: only 2 other entries.
    short = person_score({"PERSON": ["marie curie", "Alan Turing", "Grace Hopper"]})
    assert short.score == pytest.approx(config.entity_score * 0.3)
    assert short.reasons == ("entity", FEW_DISTRACTORS)

    enough = person_score({"PERSON": ["Alan Turing", "Grace Hopper", "Ada Lovelace"]})
    assert enough.score == pytest.approx(config.entity_score)
    assert FEW_DISTRACTORS not in enough.reasons


# --- Pool and extraction ---------------------------------------------------------------------


def test_pool_groups_by_type_and_ignores_case() -> None:
    a = one("Marie Curie studied radium in Paris.")
    b = one("Later, marie curie and Albert Einstein discussed radium together.")
    pool = build_pool([candidates_of(a), candidates_of(b)])
    assert pool["PERSON"] == ["Marie Curie", "Albert Einstein"]
    assert [entry.lower() for entry in pool[CONCEPT]].count("radium") == 1
    assert other_entries(pool, "PERSON", "MARIE CURIE") == ["Albert Einstein"]


def test_extract_answers_returns_best_and_alternatives_and_the_pool() -> None:
    sentences = parse(
        "Photosynthesis is the synthesis of sugars from light energy.",
        "Chlorophyll absorbs light energy in the leaves of plants.",
        "Plants convert sugars into starch for storage.",
        "Enzymes",  # dropped: too short, not in the pool
    )
    assert [s.keep for s in sentences] == [True, True, True, False]
    extraction = extract_answers(sentences, [ranked(sentences[0]), ranked(sentences[1])])

    assert [item.ranked.sentence for item in extraction.answers] == sentences[:2]
    first = extraction.answers[0]
    assert first.answer is not None
    assert len(first.alternatives) == 2
    assert all(alt.score <= first.answer.score for alt in first.alternatives)
    # spaCy tags "Photosynthesis" ORG, the document's only ORG: no distractor could be drawn,
    # so even the definition subject is penalised below the best CONCEPT.
    assert extraction.pool["ORG"] == ["Photosynthesis"]
    subject = next(a for a in [first.answer, *first.alternatives] if a.text == "Photosynthesis")
    assert subject.reasons == (DEFINITION_SUBJECT, FEW_DISTRACTORS)
    assert first.answer.answer_type == CONCEPT
    assert "Enzymes" not in extraction.pool[CONCEPT]
    assert "starch" in extraction.pool[CONCEPT]  # from a kept, unselected sentence


def test_sentence_without_candidates_gets_no_answer() -> None:
    sentences = parse("It is what they did there.")
    extraction = extract_answers(sentences, [ranked(sentences[0])])
    assert extraction.answers[0].answer is None
    assert extraction.answers[0].alternatives == []


def test_candidate_object_exposes_its_text() -> None:
    sentence = one("Marie Curie discovered radium in Paris.")
    candidate = Candidate(token_span(sentence, "radium"), CONCEPT, NOUN_CHUNK)
    assert candidate.text == "radium"


# --- TF-IDF weights shared with ranking ------------------------------------------------------


def test_tfidf_weights_average_to_ranking_salience() -> None:
    sentences = parse(
        "The enzyme binds the substrate quickly.",
        "The enzyme binds the substrate tightly.",
        "The cell membrane controls transport.",
    )
    weights = tfidf_weights(sentences)
    salience = tfidf_salience(sentences)
    for w, s in zip(weights.per_sentence, salience, strict=True):
        assert (sum(w.values()) / len(w) if w else 0.0) == pytest.approx(s)
    assert weights.max_idf == pytest.approx(max(max(w.values()) for w in weights.per_sentence if w))


# --- Stem-aware overlap -----------------------------------------------------------------------


def test_words_of_one_family_share_a_stem() -> None:
    assert stem("convolutional") == stem("convolution") == stem("convolutions")
    assert shares_most_lemmas({"convolution"}, {"convolutional"})
    assert not shares_most_lemmas({"convolution"}, {"network"})


def test_dilated_convolutions_overlaps_on_one_of_two_words() -> None:
    candidate = {"dilate", "convolution"}  # "dilated convolutions"
    answer = {"convolutional", "neural", "network"}  # "convolutional neural network"

    assert shared_lemmas(candidate, answer) == (1, 2)
    assert shared_lemmas(answer, candidate) == (1, 3)
    # Exactly half is only a hint, not "most": the lemma overlap filter still lets it through.
    assert not shares_most_lemmas(candidate, answer)
    assert not shares_most_lemmas(answer, candidate)


def test_generic_nouns_still_do_not_count_with_stems() -> None:
    assert shared_lemmas({"model", "convolution"}, {"models", "convolutional"}) == (1, 1)


def test_answer_leak_through_a_word_of_the_same_family() -> None:
    sentence = one("The network stacks convolutions to build deep convolutional models.")

    assert rejection_reason(token_span(sentence, "convolutions"), CONCEPT, sentence) == (
        ANSWER_LEAK
    )

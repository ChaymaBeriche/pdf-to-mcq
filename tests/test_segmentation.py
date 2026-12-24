"""Tests for sentence segmentation and filtering, on synthetic sentences only."""

import pytest

from mcqgen.extraction import RawBlock, document_word_counts
from mcqgen.schemas import Block, Document, ExtractionStats, Section, Sentence
from mcqgen.segmentation import (
    CONTACT_INFO,
    DANGLING_END,
    ENDS_WITH_COLON,
    NO_CLAUSE,
    NOT_REAL_WORDS,
    TOO_LONG,
    TOO_SHORT,
    SegmentationConfig,
    segment_document,
)


def make_document(*sections: list[str]) -> Document:
    """One section per list, one single-line block per text, on page 1 + its index."""
    built = [
        Section(
            title=f"Section {s}",
            first_page=1,
            last_page=len(texts),
            blocks=[Block(text, page=i + 1, section_index=s) for i, text in enumerate(texts)],
        )
        for s, texts in enumerate(sections)
    ]
    raw = [
        RawBlock(page=block.page, lines=[block.text], line_boxes=[(0, 0, 1, 1)], font_size=11)
        for section in built
        for block in section.blocks
    ]
    return Document(
        source_path="synthetic.pdf",
        sections=built,
        stats=ExtractionStats(),
        word_counts=dict(document_word_counts(raw)),
    )


def segment(*texts: str, config: SegmentationConfig | None = None) -> list[Sentence]:
    return segment_document(make_document(list(texts)), config)


def reasons(*texts: str, config: SegmentationConfig | None = None) -> list[str | None]:
    return [sentence.drop_reason for sentence in segment(*texts, config=config)]


# --- One test per rule -----------------------------------------------------------------------


def test_too_short() -> None:
    assert reasons("Mitochondria produce energy.") == [TOO_SHORT]
    assert reasons("Mitochondria produce cellular energy.") == [TOO_SHORT]
    assert reasons("Mitochondria produce most cellular energy.") == [None]


def test_too_long() -> None:
    long_sentence = "The river carries " + " and ".join(["sand"] * 40) + " to the sea."
    assert reasons(long_sentence) == [TOO_LONG]


def test_word_limits_are_configurable() -> None:
    text = "Mitochondria produce energy."
    assert reasons(text, config=SegmentationConfig(min_words=3)) == [None]
    assert reasons(text, config=SegmentationConfig(min_words=2, max_words=2)) == [TOO_LONG]


def test_no_clause_without_a_verb() -> None:
    assert reasons("The violet bridge of reasons, slowly over the shiny Tuesday elephants.") == [
        NO_CLAUSE
    ]


@pytest.mark.parametrize(
    "text",
    [
        "The model predicts the label of each image.",  # active
        "The weights are updated after each training epoch.",  # passive
        "There are three types of learning.",  # expletive "there"
    ],
)
def test_clause_with_a_subject_is_kept(text: str) -> None:
    assert reasons(text) == [None]


@pytest.mark.parametrize(
    "text",
    [
        "Fill in the missing values.",  # imperative
        "Supervised Learning Methods for Image Classification",  # verbless title
        "Can be used for clustering.",  # subjectless bullet
    ],
)
def test_sentence_without_a_clause_is_dropped(text: str) -> None:
    assert reasons(text) == [NO_CLAUSE]


@pytest.mark.parametrize(
    "text",
    [
        "We split the data as",  # ends with a conjunction
        "If each class is a mixture of Gaussians,",  # ends with a comma
        "The model assigns each input to one of",  # ends with a preposition
        "Each node passes its output to the",  # ends with a determiner
    ],
)
def test_dangling_end_is_dropped(text: str) -> None:
    assert reasons(text) == [DANGLING_END]


@pytest.mark.parametrize(
    "text",
    [
        "The model assigns each input to one of three classes.",
        "The results for every model are shown below.",  # adverbial "below"
        "The error rate goes up on noisy data and then goes down.",  # particle "down"
    ],
)
def test_complete_sentence_has_no_dangling_end(text: str) -> None:
    assert reasons(text) == [None]


@pytest.mark.parametrize(
    "text",
    [
        "Data is not random, e.g., customer data has structure.",
        "Some models are linear, i.e. they use weighted sums of inputs.",
        "The results are shown in Fig. 3 for all trained models.",
        "The bound follows from Eq. 2 and holds for every input.",
        "This idea was proposed by Smith et al. in an early study.",
        "Batch training vs. online training differs in memory use.",
        "Rare words, cf. the appendix, are replaced by a token.",
    ],
)
def test_abbreviation_period_does_not_end_a_sentence(text: str) -> None:
    assert [s.text for s in segment(text)] == [text]


def test_sentences_still_split_after_an_ordinary_period() -> None:
    sentences = segment("Data is not random, e.g., customer data has structure. Noise is random.")
    assert [s.text for s in sentences] == [
        "Data is not random, e.g., customer data has structure.",
        "Noise is random.",
    ]


def test_not_real_words_garbled_text() -> None:
    garbled = "Tbe rnethod wa5 trairied usirig tlie gradierit descerit algoritlim."
    assert reasons(garbled) == [NOT_REAL_WORDS]


def test_not_real_words_mostly_symbols() -> None:
    assert reasons("x = 3.5 + 2 y = 7 z = 4 is the result") == [NOT_REAL_WORDS]


def test_a_recurring_document_term_counts_as_a_known_word() -> None:
    sentence = "The zorbex filter removes noise from the signal quickly."
    other = "Engineers tune the zorbex filter before each long run."
    # Used once, "zorbex" is unknown, but one unknown word in eight is not enough to drop.
    assert reasons(sentence) == [None]
    strict = SegmentationConfig(min_known_share=1.0)
    assert reasons(sentence, config=strict) == [NOT_REAL_WORDS]
    # Used twice in the document, it counts as known.
    assert reasons(sentence, other, config=strict) == [None, None]


def test_contact_info_email() -> None:
    text = "Questions about the course can be sent to jane.doe@example.edu at any time."
    assert reasons(text) == [CONTACT_INFO]


def test_contact_info_url() -> None:
    text = "Course materials are available online at https://www.example.org/biology for students."
    assert reasons(text) == [CONTACT_INFO]


def test_ends_with_colon() -> None:
    assert reasons("The main stages of cell division are listed below:") == [ENDS_WITH_COLON]


def test_first_failing_rule_is_the_reason() -> None:
    # Short, verbless and ending with a colon: too_short is checked first.
    assert reasons("Main stages:") == [TOO_SHORT]


# --- Mixed input -----------------------------------------------------------------------------


def test_mixed_sentences() -> None:
    texts = [
        "A catalyst is a substance that speeds up a chemical reaction without being consumed.",
        "Cellular respiration",
        "Osmosis is the movement of water across a semipermeable membrane toward higher "
        "solute concentration.",
        "The violet bridge of reasons, slowly over the shiny Tuesday elephants.",
        "Thc cnzyme ls dcfincd as a protcin tbat catalyscs rcactions in tlie ceII.",
        "Water boils at 100 degrees Celsius at sea level (under standard pressure); this "
        "temperature drops at higher altitudes.",
        "Jane Doe, Department of Biology, Example University, jane.doe@example.edu",
        "Topic: Plant hormones",
    ]
    sentences = segment(*texts)

    assert [s.text for s in sentences] == texts
    assert [s.keep for s in sentences] == [True, False, True, False, False, True, False, False]
    assert sentences[1].drop_reason in (TOO_SHORT, NO_CLAUSE)
    assert sentences[3].drop_reason is not None
    assert sentences[4].drop_reason in (NO_CLAUSE, NOT_REAL_WORDS)
    assert sentences[6].drop_reason is not None
    assert sentences[7].drop_reason is not None
    for sentence in sentences:
        assert (sentence.drop_reason is None) == sentence.keep


def test_garbled_sentence_with_a_verb_is_not_real_words() -> None:
    # The mixed test's garbled string may lose its verb tag; this one keeps it.
    garbled = "Tbe rnethod wa5 trairied usirig tlie gradierit descerit algoritlim."
    sentences = segment("A catalyst is a substance that speeds up a chemical reaction.", garbled)
    assert [s.drop_reason for s in sentences] == [None, NOT_REAL_WORDS]


# --- Structure -------------------------------------------------------------------------------


def test_sentences_keep_order_and_location_within_sections() -> None:
    document = make_document(
        [
            "Plants absorb light through their leaves. Roots take up water from the soil.",
            "Leaves",
            "Stomata let carbon dioxide enter the leaf during the day.",
        ],
        ["Animals breathe oxygen through their lungs or their gills."],
    )
    sentences = segment_document(document)

    located = [(s.section_index, s.block_index, s.page, s.position) for s in sentences]
    assert located == [(0, 0, 1, 0), (0, 0, 1, 1), (0, 1, 2, 2), (0, 2, 3, 3), (1, 0, 1, 0)]
    assert sentences[0].text == "Plants absorb light through their leaves."
    assert sentences[1].text == "Roots take up water from the soil."
    # Dropped sentences are returned too, so positions count them.
    assert [s.keep for s in sentences] == [True, True, False, True, True]


def test_span_carries_the_parse_for_later_stages() -> None:
    text = "Marie Curie discovered polonium in Paris in 1898 with her husband."
    [sentence] = segment(text)
    assert sentence.span is not None
    assert sentence.span.text == text
    entities = {(ent.text, ent.label_) for ent in sentence.span.ents}
    assert ("Marie Curie", "PERSON") in entities
    assert ("1898", "DATE") in entities


@pytest.mark.parametrize("text", ["", "   "])
def test_blank_blocks_give_no_sentence(text: str) -> None:
    assert segment(text) == []

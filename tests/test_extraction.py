"""Tests for PDF extraction, on small PDFs built here with PyMuPDF."""

from pathlib import Path

import pymupdf
import pytest

from mcqgen.extraction import (
    HEADER_FOOTER,
    LINK_OR_COPYRIGHT,
    PAGE_NUMBER,
    PRINTER_STAMP,
    SHREDDED_MATH,
    TITLE_SLIDE,
    ExtractionConfig,
    PageRangeError,
    RawBlock,
    document_vocabulary,
    extract_document,
    is_page_number,
    is_printer_stamp,
    is_shredded_math,
    join_lines,
    normalise_line,
    reading_order,
    remove_citations,
)
from mcqgen.schemas import Document

# Text item: (x, y, text, font size). Lines of one text ("\n") end up in the same block;
# items placed far apart end up in separate blocks.
Item = tuple[float, float, str, float]
UNICODE_FONT = "unicode"  # embedded fallback font, for characters base-14 fonts lack


def make_pdf(path: Path, pages: list[list[Item]], font: str = "helv") -> Path:
    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page(width=595, height=842)
        if font == UNICODE_FONT:
            page.insert_font(fontname=UNICODE_FONT, fontbuffer=pymupdf.Font("cjk").buffer)
        for x, y, text, size in items:
            page.insert_text((x, y), text, fontname=font, fontsize=size)
    doc.subset_fonts()
    doc.save(path)
    doc.close()
    return path


def texts(document: Document) -> list[str]:
    return [block.text for section in document.sections for block in section.blocks]


NUMBERS = ("one", "two", "three", "four", "five", "six")


def body(n: int) -> Item:
    """A distinct paragraph for page ``n``."""
    return (72, 300, f"Paragraph number {NUMBERS[n]} explains it.", 11)


def test_repeated_header_is_removed(tmp_path: Path) -> None:
    pages = [[(72, 40, f"Machine Learning Notes, week {n + 1}", 9), body(n)] for n in range(4)]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages))

    assert texts(document) == [body(n)[2] for n in range(4)]
    assert document.stats.dropped[HEADER_FOOTER] == 4


def test_page_numbers_are_removed(tmp_path: Path) -> None:
    pages = [[body(0), (290, 800, "3", 9)], [body(1), (280, 800, "2 / 15", 9)]]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages))

    assert texts(document) == [body(0)[2], body(1)[2]]
    assert document.stats.dropped[PAGE_NUMBER] == 2


def test_printer_stamps_links_and_copyright_are_removed(tmp_path: Path) -> None:
    pages = [
        [
            (20, 20, "Mon Sep 24 12:39:54 2018", 6),
            (20, 60, "lecture01.pdf", 6),
            body(0),
            (72, 500, "See http://www.example.com/course/notes", 9),
            (72, 600, "© 2023 Example University", 9),
        ]
    ]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages))

    assert texts(document) == [body(0)[2]]
    assert document.stats.dropped[PRINTER_STAMP] == 2
    assert document.stats.dropped[LINK_OR_COPYRIGHT] == 2


def test_ligatures_are_normalised(tmp_path: Path) -> None:
    pages = [[(72, 100, "Scientiﬁc ﬁndings are signiﬁcant.", 11)]]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages, font=UNICODE_FONT))

    assert texts(document) == ["Scientific findings are significant."]


def test_hyphenated_words_are_rejoined_or_kept(tmp_path: Path) -> None:
    pages = [
        [
            (72, 100, "This is an im-\nportant result.", 11),
            (72, 300, "We use a transformer-\nbased model.", 11),
        ]
    ]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages))

    assert texts(document) == ["This is an important result.", "We use a transformer-based model."]


def test_hyphen_is_dropped_for_a_word_the_document_uses_unbroken(tmp_path: Path) -> None:
    # WordNet does not know "adversarial"; the document itself does.
    pages = [
        [
            (72, 100, "An adversarial example fools the model.", 11),
            (72, 300, "We describe an ad-\nversarial use case.", 11),
        ]
    ]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages))

    assert texts(document) == [
        "An adversarial example fools the model.",
        "We describe an adversarial use case.",
    ]


def test_hyphen_is_kept_in_a_compound_never_written_unbroken(tmp_path: Path) -> None:
    pages = [[(72, 100, "This is a state-of-\nthe-art method for state tracking.", 11)]]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages))

    assert texts(document) == ["This is a state-of-the-art method for state tracking."]


def test_document_vocabulary_leaves_out_broken_word_halves() -> None:
    box = (0.0, 0.0, 1.0, 1.0)
    block = RawBlock(1, ["an adversarial ad-", "versarial well-known"], [box, box], 10.0)

    assert document_vocabulary([block]) == {"an", "adversarial", "well", "known"}


def test_document_vocabulary_ignores_latex_command_names() -> None:
    box = (0.0, 0.0, 1.0, 1.0)
    block = RawBlock(1, [r"the \multicolumn{cols} token"], [box], 10.0)

    assert document_vocabulary([block]) == {"the", "cols", "token"}


def test_latex_command_does_not_rejoin_a_hyphenated_word(tmp_path: Path) -> None:
    pages = [
        [
            (72, 100, r"Cells are merged with \multicolumn in LaTeX.", 11),
            (72, 300, "We report Multi-\ncolumn Recognition scores.", 11),
        ]
    ]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages))

    assert texts(document)[1] == "We report Multi-column Recognition scores."


def test_citation_brackets_are_removed(tmp_path: Path) -> None:
    text = "Tables are common [6]. Datasets exist [6,12,38] and more [21–34]."
    pages = [[(72, 100, text, 11)]]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages, font=UNICODE_FONT))

    assert texts(document) == ["Tables are common. Datasets exist and more."]


def test_chapters_become_sections(tmp_path: Path) -> None:
    pages = [
        [(72, 100, "CHAPTER 1: INTRODUCTION", 16), body(0)],
        [body(1)],
        [(72, 100, "Chapter 2:", 16), (72, 120, "SUPERVISED LEARNING", 16), body(2)],
    ]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages))

    sections = [(s.title, s.first_page, s.last_page) for s in document.sections]
    assert sections == [
        ("CHAPTER 1: INTRODUCTION", 1, 2),
        ("Chapter 2: SUPERVISED LEARNING", 3, 3),
    ]
    assert [[b.text for b in s.blocks] for s in document.sections] == [
        [body(0)[2], body(1)[2]],
        [body(2)[2]],
    ]
    assert [b.section_index for s in document.sections for b in s.blocks] == [0, 0, 1]


def test_without_chapters_the_document_is_one_section(tmp_path: Path) -> None:
    document = extract_document(make_pdf(tmp_path / "doc.pdf", [[body(0)], [body(1)]]))

    assert [(s.title, s.first_page, s.last_page) for s in document.sections] == [("", 1, 2)]


def test_repeated_title_slide_content_is_dropped(tmp_path: Path) -> None:
    def chapter(n: int) -> list[Item]:
        return [
            (72, 60, "Lecture Slides for", 9),
            (72, 100, f"CHAPTER {n}: TOPIC {'AB'[n - 1]}", 16),
            body(n),
        ]

    # Six pages, so the title slide (two pages) is too rare to count as a header.
    pages = [chapter(1), [body(0)], [body(3)], chapter(2), [body(4)], [body(5)]]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages))

    assert "Lecture Slides for" not in texts(document)
    assert document.stats.dropped[TITLE_SLIDE] == 2
    assert [s.title for s in document.sections] == ["CHAPTER 1: TOPIC A", "CHAPTER 2: TOPIC B"]


def test_extraction_stops_at_references(tmp_path: Path) -> None:
    pages = [
        [body(0), (72, 500, "References", 12), (72, 540, "1. Smith, J. A study of tables.", 9)],
        [(72, 100, "2. Doe, J. Another study of tables.", 9)],
    ]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages))

    assert texts(document) == [body(0)[2]]
    assert document.stats.references_page == 1
    assert document.sections[0].last_page == 1


def test_shredded_math_block_is_dropped(tmp_path: Path) -> None:
    pages = [[body(0), (72, 500, "x\ni\n=\n1\nn", 11), (72, 650, "( 0.61 , 0.06 ) ( 0.58 )", 11)]]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages))

    assert texts(document) == [body(0)[2]]
    assert document.stats.dropped[SHREDDED_MATH] == 2


def test_slide_title_and_bullets_stay_separate(tmp_path: Path) -> None:
    pages = [
        [
            (72, 60, "Supervised Learning", 20),
            (
                72,
                90,
                "▶ Classification predicts a\n   class label\n▶ Regression predicts a number",
                11,
            ),
        ]
    ]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages, font=UNICODE_FONT))

    assert texts(document) == [
        "Supervised Learning",
        "Classification predicts a class label",
        "Regression predicts a number",
    ]


def test_two_columns_are_read_one_after_the_other(tmp_path: Path) -> None:
    left = "Left column first line\nleft column second line\nleft column third line"
    right = "Right column first line\nright column second line\nright column third line"
    pages = [[(50, 100, left, 10), (320, 100, right, 10), (50, 300, "Left again below.", 10)]]
    document = extract_document(make_pdf(tmp_path / "doc.pdf", pages))

    assert texts(document) == [
        "Left column first line left column second line left column third line",
        "Left again below.",
        "Right column first line right column second line right column third line",
    ]


def test_scanned_page_warns_without_failing(tmp_path: Path) -> None:
    path = make_pdf(tmp_path / "doc.pdf", [[body(0)], []])
    doc = pymupdf.open(path)
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20), False)
    doc[1].insert_image(pymupdf.Rect(50, 50, 500, 700), pixmap=pixmap)
    doc.save(tmp_path / "scanned.pdf")
    doc.close()

    with pytest.warns(UserWarning, match="page 2"):
        document = extract_document(tmp_path / "scanned.pdf")
    assert document.stats.scanned_pages == [2]
    assert texts(document) == [body(0)[2]]


def test_stats_account_for_every_block(tmp_path: Path) -> None:
    pages = [[(72, 40, f"Header {n}", 9), body(n), (290, 800, str(n + 1), 9)] for n in range(4)]
    stats = extract_document(make_pdf(tmp_path / "doc.pdf", pages)).stats

    assert stats.pages == 4
    assert stats.blocks_kept == 4
    assert stats.blocks_read == stats.blocks_kept + sum(stats.dropped.values())


# --- Unit tests of the small functions ---------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("\uf0a8Data is cheap", ("Data is cheap", True)),
        ("• first point", ("first point", True)),
        ("– a dashed item", ("a dashed item", True)),
        ("ranges 21–34 stay", ("ranges 21–34 stay", False)),
        ("eﬃcient \u00adsoft hyphen", ("efficient soft hyphen", False)),
    ],
)
def test_normalise_line(line: str, expected: tuple[str, bool]) -> None:
    assert normalise_line(line) == expected


@pytest.mark.parametrize("text", ["3", "12", "2 / 15", "Page 4 of 9", "- 7 -"])
def test_is_page_number(text: str) -> None:
    assert is_page_number(text)


@pytest.mark.parametrize("text", ["3 results", "Figure 2", "2.5 trillion"])
def test_is_not_page_number(text: str) -> None:
    assert not is_page_number(text)


def test_printer_stamp_detection() -> None:
    assert is_printer_stamp(["L", "Mon Sep 24 12:39:54 2018", "1"])
    assert is_printer_stamp(["arXiv:2210.17246v1 [cs.IR] 31 Oct 2022"])
    assert not is_printer_stamp(["Market basket analysis"])
    assert not is_printer_stamp(["Received: date / Accepted: date"])


def test_shredded_math_detection() -> None:
    config = ExtractionConfig()
    assert is_shredded_math(["A c c u r a c y ( % )"], config)
    assert not is_shredded_math(["An agent acts in an environment."], config)


def test_join_lines() -> None:
    def known(word: str) -> bool:
        return word.lower() in {"important"}

    assert join_lines(["an im-", "portant", "point"], known) == "an important point"
    assert join_lines(["a well-", "known fact"], known) == "a well-known fact"
    assert join_lines(["PubTab-", "Net data"], known) == "PubTab-Net data"
    assert join_lines(["first line", "Second line"], known) == "first line Second line"


def test_remove_citations_keeps_other_brackets() -> None:
    assert remove_citations("see [4] and [a] or [1, 2] or [21–34]") == "see and [a] or or"


def test_reading_order_reads_slide_grid_by_rows() -> None:
    # Two rows of two slides: rows are further apart than columns.
    rects = [(300, 10, 400, 20), (10, 300, 100, 310), (10, 10, 100, 20), (300, 300, 400, 310)]
    assert reading_order(rects) == [2, 0, 1, 3]


def test_reading_order_reads_two_columns_one_after_the_other() -> None:
    # Paragraph gaps line up across the columns, but the gutter is wider.
    rects = [(10, 10, 280, 100), (10, 105, 280, 200), (300, 10, 580, 100), (300, 105, 580, 200)]
    assert reading_order(rects) == [0, 1, 2, 3]


def test_page_range_reads_only_those_pages(tmp_path: Path) -> None:
    pages = [[(72, 40, f"Machine Learning Notes, week {n + 1}", 9), body(n)] for n in range(6)]
    path = make_pdf(tmp_path / "doc.pdf", pages)

    document = extract_document(path, pages=(2, 5))

    # Pages keep their numbers in the whole PDF; the header is found among the pages read.
    assert texts(document) == [body(n)[2] for n in range(1, 5)]
    assert [block.page for section in document.sections for block in section.blocks] == [
        2,
        3,
        4,
        5,
    ]
    assert (document.sections[0].first_page, document.sections[0].last_page) == (2, 5)
    assert document.stats.pages == 4
    assert document.stats.dropped[HEADER_FOOTER] == 4


@pytest.mark.parametrize("pages", [(0, 2), (3, 2), (5, 7)])
def test_page_range_outside_the_document(tmp_path: Path, pages: tuple[int, int]) -> None:
    path = make_pdf(tmp_path / "doc.pdf", [[body(n)] for n in range(6)])

    with pytest.raises(PageRangeError, match="not within the document's pages 1-6"):
        extract_document(path, pages=pages)

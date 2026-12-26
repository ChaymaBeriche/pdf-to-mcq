"""Turn a PDF into cleaned text blocks grouped into sections.

This stage cleans characters and layout only: it removes page furniture (headers, footers,
page numbers, stamps), links, shredded math and references, and repairs the text that is
left. Deciding which sentences are usable for questions is the next stage's job.
"""

import math
import re
import unicodedata
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import pymupdf

from mcqgen.schemas import Block, Document, ExtractionStats, Section

Rect = tuple[float, float, float, float]

# A word broken by a hyphen at the end of a line.
_HYPHEN_END = re.compile(r"([^\W\d_]+)-$")

# Reasons a block can be dropped, in the order they are checked (the first match is counted).
EMPTY = "empty"
PAGE_NUMBER = "page_number"
PRINTER_STAMP = "printer_stamp"
HEADER_FOOTER = "header_footer"
LINK_OR_COPYRIGHT = "link_or_copyright"
SHREDDED_MATH = "shredded_math"
AFTER_REFERENCES = "after_references"
SECTION_HEADING = "section_heading"  # not lost: the text becomes the section's title
TITLE_SLIDE = "title_slide"
DROP_REASONS = (
    EMPTY,
    PAGE_NUMBER,
    PRINTER_STAMP,
    HEADER_FOOTER,
    LINK_OR_COPYRIGHT,
    SHREDDED_MATH,
    AFTER_REFERENCES,
    SECTION_HEADING,
    TITLE_SLIDE,
)


@dataclass(frozen=True)
class ExtractionConfig:
    """Thresholds, tuned on the sample PDFs with scripts/inspect_extraction.py.

    Attributes:
        header_footer_min_share: a block repeated (digits ignored) on at least this share of
            pages is a header or footer. 0.35 still catches running heads that alternate
            between even and odd pages, and stays above repeated slide content.
        header_footer_min_pages: ...and on at least this many pages.
        min_letter_share: blocks with a lower share of letters among non-space characters are
            shredded math or tables of numbers.
        max_short_line_share: blocks where at least this share of lines have
            ``short_line_chars`` characters or fewer are shredded math.
        short_line_chars: see ``max_short_line_share``.
        max_single_char_token_share: blocks of ``min_tokens_for_spacing`` words or more where
            at least this share of words is one character long are letter-spaced
            ("A c c u r a c y") or formulas.
        min_tokens_for_spacing: see ``max_single_char_token_share``.
        link_line_share: blocks where at least this share of lines are URLs, e-mail addresses
            or copyright lines are dropped.
        scanned_max_chars: a page with fewer characters than this and with images is
            probably scanned.
        title_slide_window: how many blocks around a chapter heading can be title-slide content.
    """

    header_footer_min_share: float = 0.35
    header_footer_min_pages: int = 3
    min_letter_share: float = 0.5
    max_short_line_share: float = 0.5
    short_line_chars: int = 2
    max_single_char_token_share: float = 0.5
    min_tokens_for_spacing: int = 4
    link_line_share: float = 0.5
    scanned_max_chars: int = 25
    title_slide_window: int = 6


@dataclass
class RawBlock:
    """A block as read from the page, before its lines are joined.

    ``line_boxes`` runs parallel to ``lines``. ``bullet`` says the first line started with
    a bullet symbol, which is removed from the text.
    """

    page: int
    lines: list[str]
    line_boxes: list[Rect]
    font_size: float
    bullet: bool = False

    @property
    def bbox(self) -> Rect:
        return _union(self.line_boxes)

    @property
    def text(self) -> str:
        """The lines joined with spaces, without repairing hyphens: enough for the filters."""
        return " ".join(line.strip() for line in self.lines).strip()


@dataclass
class _Pipeline:
    """Blocks still in play, and counts of dropped ones."""

    blocks: list[RawBlock]
    dropped: Counter[str] = field(default_factory=Counter)

    def drop(self, keep: Callable[[RawBlock], str | None]) -> None:
        """Drop each block for which ``keep`` returns a reason."""
        kept = []
        for block in self.blocks:
            reason = keep(block)
            if reason is None:
                kept.append(block)
            else:
                self.dropped[reason] += 1
        self.blocks = kept


def _union(boxes: Sequence[Rect]) -> Rect:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


# --- Reading ---------------------------------------------------------------------------------


def reading_order(rects: Sequence[Rect]) -> list[int]:
    """Order boxes for reading with a recursive XY-cut.

    The boxes are split at the widest empty band, horizontal or vertical, and each side is
    ordered the same way. The widest gap is usually the most structural one: on a sheet of
    slide thumbnails the rows are further apart than the columns, so slides are read row by
    row; on a two-column paper the gutter is wider than any paragraph gap that happens to
    line up across both columns, so columns are read one after the other.

    Returns:
        Indices into ``rects``, in reading order.
    """

    def widest_gap(indices: list[int]) -> tuple[float, int, float] | None:
        best = None
        for axis in (1, 0):  # y first, so equal gaps cut into rows
            spans = sorted((rects[i][axis], rects[i][axis + 2]) for i in indices)
            reach = spans[0][1]
            for start, end in spans[1:]:
                if start > reach and (best is None or start - reach > best[0]):
                    best = (start - reach, axis, (start + reach) / 2)
                reach = max(reach, end)
        return best

    def order(indices: list[int]) -> list[int]:
        if len(indices) <= 1:
            return indices
        gap = widest_gap(indices)
        if gap is None:
            return sorted(indices, key=lambda i: (rects[i][1], rects[i][0]))
        _, axis, cut = gap
        before = [i for i in indices if rects[i][axis] < cut]
        after = [i for i in indices if rects[i][axis] >= cut]
        return order(before) + order(after)

    return order(list(range(len(rects))))


def has_image_bullet(first_line: Rect, font_size: float, images: Sequence[Rect]) -> bool:
    """Whether a small image sits just left of a line, as a bullet drawn as a picture."""
    x0, y0, _, y1 = first_line
    limit = 1.5 * max(font_size, 1.0)
    return any(
        ix1 - ix0 <= limit
        and iy1 - iy0 <= limit
        and iy0 < y1
        and iy1 > y0
        and 0 <= x0 - ix1 <= 2 * limit
        for ix0, iy0, ix1, iy1 in images
    )


def read_page_blocks(page: pymupdf.Page) -> list[RawBlock]:
    """Read the text blocks of a page in reading order, with their dominant font size."""
    raw_blocks = page.get_text("dict")["blocks"]
    images = [tuple(raw["bbox"]) for raw in raw_blocks if raw["type"] == 1]
    blocks = []
    for raw in raw_blocks:
        if raw["type"] != 0:  # image
            continue
        lines, boxes = [], []
        sizes: Counter[float] = Counter()
        for line in raw["lines"]:
            text = "".join(span["text"] for span in line["spans"])
            if not text.strip():
                continue
            lines.append(text)
            boxes.append(tuple(line["bbox"]))
            for span in line["spans"]:
                sizes[round(span["size"], 1)] += len(span["text"].strip())
        if lines:
            size = sizes.most_common(1)[0][0] if sizes else 0.0
            bullet = has_image_bullet(boxes[0], size, images)
            blocks.append(RawBlock(page.number + 1, lines, boxes, size, bullet))
    order = reading_order([b.bbox for b in blocks])
    return [blocks[i] for i in order]


# --- Characters ------------------------------------------------------------------------------

# Bullet symbols, removed wherever they appear.
BULLETS = "•◦▪▫■□●○◉▶►▸▹▻‣⁃∙➢➣➤❖◆◇✦✧"
# Dashes and asterisks are only bullets at the start of a line, followed by a space.
_LEADING_DASH = re.compile(r"^\s*[-–—*·]\s+")


def normalise_line(line: str) -> tuple[str, bool]:
    """Clean the characters of one line.

    Applies NFKC (which also splits ligatures such as "ﬁ"), removes private-use characters
    (symbol-font bullets), control and format characters, and bullet symbols.

    Returns:
        The cleaned line, and whether it started with a bullet.
    """
    line = unicodedata.normalize("NFKC", line)
    stripped = line.lstrip()
    starts_with_bullet = bool(stripped) and (
        stripped[0] in BULLETS
        or unicodedata.category(stripped[0]) == "Co"
        or bool(_LEADING_DASH.match(stripped))
    )
    line = "".join(
        c
        for c in line
        if c not in BULLETS and unicodedata.category(c) not in ("Co", "Cc", "Cf", "Cs")
    )
    line = _LEADING_DASH.sub("", line)
    return re.sub(r"\s+", " ", line).strip(), starts_with_bullet


def normalise_block(block: RawBlock) -> list[RawBlock]:
    """Clean every line, then split the block wherever a line starts with a bullet.

    PyMuPDF sometimes puts a whole list in one block; splitting keeps one bullet per block.
    """
    pieces: list[RawBlock] = []
    for line, box in zip(block.lines, block.line_boxes, strict=True):
        text, bullet = normalise_line(line)
        if not text:
            continue
        if bullet or not pieces:
            bullet = bullet or (not pieces and block.bullet)
            pieces.append(RawBlock(block.page, [text], [box], block.font_size, bullet))
        else:
            pieces[-1].lines.append(text)
            pieces[-1].line_boxes.append(box)
    return pieces


def is_continuation(previous: RawBlock, block: RawBlock) -> bool:
    """Whether ``block`` is a wrapped line that PyMuPDF split from ``previous``.

    True when it has no bullet, starts in lowercase or follows a hyphenated line end, sits
    right under ``previous`` at the same indentation or deeper, and uses about the same
    font size.
    """
    if block.page != previous.page or block.bullet:
        return False
    if not (block.lines[0][0].islower() or _HYPHEN_END.search(previous.lines[-1])):
        return False
    px0, _, px1, py1 = previous.bbox
    x0, y0, _, _ = block.bbox
    size = max(previous.font_size, block.font_size, 1.0)
    return (
        abs(previous.font_size - block.font_size) <= 1.5
        and -0.3 * size <= y0 - py1 <= 0.6 * size
        and px0 - 2 <= x0 < px1
    )


def merge_continuations(blocks: list[RawBlock]) -> list[RawBlock]:
    """Merge wrapped lines back into the block they continue."""
    merged: list[RawBlock] = []
    for block in blocks:
        if merged and is_continuation(merged[-1], block):
            merged[-1].lines.extend(block.lines)
            merged[-1].line_boxes.extend(block.line_boxes)
        else:
            merged.append(block)
    return merged


# --- Page furniture --------------------------------------------------------------------------


def furniture_key(text: str) -> str:
    """Key under which headers and footers repeat: lowercase, digit runs replaced by '#'."""
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", text.lower())).strip()


def find_repeated(blocks: Sequence[RawBlock], n_pages: int, config: ExtractionConfig) -> set[str]:
    """Keys of the blocks that repeat on a large share of pages: headers and footers."""
    pages_by_key: defaultdict[str, set[int]] = defaultdict(set)
    for block in blocks:
        pages_by_key[furniture_key(block.text)].add(block.page)
    needed = max(config.header_footer_min_pages, config.header_footer_min_share * n_pages)
    return {key for key, pages in pages_by_key.items() if len(pages) >= needed}


_PAGE_NUMBER = re.compile(
    r"^[-–—\s]*(?:page\s*)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?[-–—\s]*$", re.IGNORECASE
)


def is_page_number(text: str) -> bool:
    """'3', '2 / 15', 'Page 4 of 9', '- 7 -'."""
    return bool(_PAGE_NUMBER.match(text))


_FILE_NAME = re.compile(
    r"^[\w.~()\- ]+\.(?:pdf|docx?|pptx?|xlsx?|odt|odp|tex|txt|ps|eps|dvi|key|rtf|html?)$",
    re.IGNORECASE,
)
_ARXIV = re.compile(r"^arxiv:\S+(?:\s*\[[\w.\-]+\])?", re.IGNORECASE)
_TIME = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?", re.IGNORECASE)
_DATE = re.compile(r"\b\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4}\b")
_DATE_WORDS = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|tues|wed|thu"
    r"|thur|thurs|fri|sat|sun|january|february|march|april|may|june|july|august|september"
    r"|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b\.?",
    re.IGNORECASE,
)


def is_stamp_line(line: str) -> bool:
    """A line that is only a date/time, a file name or an arXiv identifier."""
    line = line.strip()
    if _FILE_NAME.match(line):
        return True
    rest = _ARXIV.sub("", line)
    is_arxiv = rest != line
    rest, n_times = _TIME.subn("", rest)
    rest, n_dates = _DATE.subn("", rest)
    rest, n_words = _DATE_WORDS.subn("", rest)
    if re.search(r"[^\W\d_]", rest):  # letters left: real text
        return False
    return is_arxiv or n_times > 0 or n_dates > 0 or (n_words > 0 and bool(re.search(r"\d", rest)))


def is_printer_stamp(lines: Sequence[str]) -> bool:
    """Lines that are all stamps (or one or two stray characters), with at least one stamp."""
    stamps = [is_stamp_line(line) for line in lines]
    return any(stamps) and all(
        s or len(line.strip()) <= 2 for s, line in zip(stamps, lines, strict=True)
    )


_LINK = re.compile(
    r"https?://\S+|www\.\S+|[\w.+\-]+@[\w\-]+(?:\.[\w\-]+)+|\b[\w\-]+(?:\.[\w\-]+)*"
    r"\.(?:com|org|edu|net|gov|io)\b\S*",
    re.IGNORECASE,
)
_COPYRIGHT = re.compile(r"©|\bcopyright\b|\(c\)\s*\d{4}", re.IGNORECASE)


def _letters(text: str) -> int:
    return sum(c.isalpha() for c in text)


def is_link_or_copyright_line(line: str) -> bool:
    """A copyright line, or a line that is mostly URLs or e-mail addresses."""
    if _COPYRIGHT.search(line):
        return True
    letters = _letters(line)
    return letters > 0 and _letters(_LINK.sub("", line)) < 0.3 * letters


def is_link_or_copyright(lines: Sequence[str], config: ExtractionConfig) -> bool:
    share = sum(map(is_link_or_copyright_line, lines)) / len(lines)
    return share >= config.link_line_share


def is_shredded_math(lines: Sequence[str], config: ExtractionConfig) -> bool:
    """Formulas and tables broken into fragments: few letters, tiny lines or spaced letters."""
    text = "".join("".join(line.split()) for line in lines)
    if not text or _letters(text) < config.min_letter_share * len(text):
        return True
    short = sum(len(line.strip()) <= config.short_line_chars for line in lines)
    if short >= config.max_short_line_share * len(lines):
        return True
    tokens = " ".join(lines).split()
    single = sum(len(token) == 1 for token in tokens)
    return len(
        tokens
    ) >= config.min_tokens_for_spacing and single >= config.max_single_char_token_share * len(
        tokens
    )


def drop_reason(block: RawBlock, repeated: set[str], config: ExtractionConfig) -> str | None:
    """Why a block is page furniture or noise, or None to keep it.

    Chapter headings are always kept: "CHAPTER 5:" alone repeats like a running head.
    """
    text = block.text
    if not text:
        return EMPTY
    if is_chapter_heading(text):
        return None
    if is_page_number(text):
        return PAGE_NUMBER
    if is_printer_stamp(block.lines):
        return PRINTER_STAMP
    if furniture_key(text) in repeated:
        return HEADER_FOOTER
    if is_link_or_copyright(block.lines, config):
        return LINK_OR_COPYRIGHT
    if is_shredded_math(block.lines, config):
        return SHREDDED_MATH
    return None


# --- Structure -------------------------------------------------------------------------------

_REFERENCES = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s*)?(?:references|bibliography)\s*:?$", re.IGNORECASE
)
_CHAPTER = re.compile(r"^chapter\s+\d+\s*:", re.IGNORECASE)


def is_references_heading(text: str) -> bool:
    """'References', 'Bibliography', '7 References'."""
    return bool(_REFERENCES.match(text.strip()))


def is_chapter_heading(text: str) -> bool:
    """'CHAPTER 5:' at the start of a block, in any case."""
    return bool(_CHAPTER.match(text.strip()))


def _is_title_text(text: str) -> bool:
    """A short line without lowercase letters, such as 'BAYESIAN DECISION THEORY'."""
    return len(text.split()) <= 10 and not any(c.islower() for c in text)


def title_slide_keys(blocks: Sequence[RawBlock], headings: Sequence[int], window: int) -> set[str]:
    """Keys of the blocks that come back next to most chapter headings: title-slide content.

    A block counts when it lies within ``window`` blocks of a heading, on the same page,
    for at least half of the headings (and at least two).
    """
    if len(headings) < 2:
        return set()
    counts: Counter[str] = Counter()
    for h in headings:
        counts.update(
            {
                furniture_key(blocks[i].text)
                for i in range(max(h - window, 0), min(h + window + 1, len(blocks)))
                if i not in headings and blocks[i].page == blocks[h].page
            }
        )
    needed = max(2, math.ceil(len(headings) / 2))
    return {key for key, count in counts.items() if count >= needed}


# --- Text repair -----------------------------------------------------------------------------


@lru_cache(maxsize=65536)
def in_wordnet(word: str) -> bool:
    """Whether WordNet knows the word, inflections included."""
    from nltk.corpus import wordnet

    return bool(wordnet.synsets(word.lower()))


_WORD_START = re.compile(r"[^\W\d_]+")


def document_word_counts(blocks: Sequence[RawBlock]) -> Counter[str]:
    r"""How often each lowercased word appears in the document without a line-break hyphen.

    The two halves of a word broken across lines ("ad-" / "versarial") are left out, and a
    hyphen inside a line separates words, so "well-known" adds "well" and "known". LaTeX
    command names (a word right after a backslash, as in "\multicolumn") are not prose and
    are left out too.

    Known limitation: when the source spells a word both ways, one unbroken use is enough to
    drop the hyphen. A paper that writes both "Multi-column Recall" and "the multicolumn
    string" gets "Multi-" / "column" joined as "Multicolumn".
    """
    words: Counter[str] = Counter()
    for block in blocks:
        broken = False  # the previous line ended with a hyphenated fragment
        for line in block.lines:
            matches = list(_WORD_START.finditer(line))
            ends_broken = bool(_HYPHEN_END.search(line.rstrip()))
            first = 1 if broken and line.lstrip()[:1].isalpha() else 0
            last = len(matches) - 1 if ends_broken else len(matches)
            words.update(
                match.group(0).lower()
                for match in matches[first:last]
                if line[match.start() - 1 : match.start()] != "\\"
            )
            broken = ends_broken
    return words


def document_vocabulary(blocks: Sequence[RawBlock]) -> frozenset[str]:
    """Lowercased words that appear in the document without a line-break hyphen.

    See ``document_word_counts`` for what counts as a word.
    """
    return frozenset(document_word_counts(blocks))


def word_checker(vocabulary: frozenset[str]) -> Callable[[str], bool]:
    """Known words: in the document's own vocabulary, or else in WordNet."""

    def is_word(word: str) -> bool:
        return word.lower() in vocabulary or in_wordnet(word)

    return is_word


def join_lines(lines: Sequence[str], is_word: Callable[[str], bool] = in_wordnet) -> str:
    """Join lines with spaces, re-joining words hyphenated across a line break.

    "im-" + "portant" becomes "important" when the next line starts in lowercase and
    ``is_word`` knows the joined word (see ``word_checker``); otherwise the hyphen is kept
    ("transformer-based"). Before an uppercase letter the hyphen is always kept ("PubTab-" +
    "Net" becomes "PubTab-Net").
    """
    text = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        end = _HYPHEN_END.search(text)
        if end and line[0].islower():
            start = _WORD_START.match(line)
            joined = end.group(1) + (start.group(0) if start else "")
            text = (text[:-1] if is_word(joined) else text) + line
        elif end and line[0].isupper():
            text += line
        else:
            text = f"{text} {line}" if text else line
    return text


_CITATION = re.compile(r"\s*\[\d+(?:\s*[,\-–—]\s*\d+)*\]")


def remove_citations(text: str) -> str:
    """Remove numeric citation brackets: [6], [6,12,38], [21–34]."""
    return _CITATION.sub("", text)


def block_text(block: RawBlock, is_word: Callable[[str], bool] = in_wordnet) -> str:
    """The final text of a block."""
    text = remove_citations(join_lines(block.lines, is_word))
    return re.sub(r"\s+", " ", text).strip()


# --- Document --------------------------------------------------------------------------------


def find_scanned_pages(pages: Iterable[pymupdf.Page], config: ExtractionConfig) -> list[int]:
    """Pages with almost no text but with images: probably scanned (1-based numbers)."""
    scanned = []
    for page in pages:
        if len(page.get_text().strip()) < config.scanned_max_chars and (
            page.get_images() or page.get_image_info()
        ):
            scanned.append(page.number + 1)
    return scanned


def _build_sections(
    pipeline: _Pipeline,
    first_page: int,
    last_page: int,
    config: ExtractionConfig,
    is_word: Callable[[str], bool],
) -> list[Section]:
    """Split the blocks into chapters, dropping headings and repeated title-slide content."""
    blocks = pipeline.blocks
    headings = [i for i, b in enumerate(blocks) if is_chapter_heading(b.text)]
    if not headings:
        return [Section("", first_page, last_page, [_to_block(b, is_word) for b in blocks])]

    # A heading with nothing after the colon takes its title from the next block.
    titles: dict[int, str] = {}
    absorbed: set[int] = set()
    for h in headings:
        title = blocks[h].text
        nxt = h + 1
        if (
            not title.split(":", 1)[1].strip()
            and nxt < len(blocks)
            and nxt not in headings
            and blocks[nxt].page == blocks[h].page
            and _is_title_text(blocks[nxt].text)
        ):
            title = f"{title} {blocks[nxt].text}"
            absorbed.add(nxt)
        titles[h] = re.sub(r"\s+", " ", title).strip()

    title_keys = title_slide_keys(blocks, headings, config.title_slide_window)
    sections: list[Section] = []
    current: Section | None = None
    if headings[0] > 0:
        current = Section("", first_page, blocks[headings[0]].page)
        sections.append(current)
    for i, block in enumerate(blocks):
        if i in titles:
            current = Section(titles[i], block.page, block.page)
            sections.append(current)
            pipeline.dropped[SECTION_HEADING] += 1
            continue
        if i in absorbed:
            pipeline.dropped[SECTION_HEADING] += 1
            continue
        near_heading = any(abs(i - h) <= config.title_slide_window for h in headings)
        if near_heading and furniture_key(block.text) in title_keys:
            pipeline.dropped[TITLE_SLIDE] += 1
            continue
        assert current is not None
        current.blocks.append(_to_block(block, is_word))
        current.last_page = max(current.last_page, block.page)
    return [s for s in sections if s.blocks or s.title]


def _to_block(block: RawBlock, is_word: Callable[[str], bool]) -> Block:
    """The final block; its section index is set once sections are known."""
    text = block_text(block, is_word)
    return Block(text, block.page, section_index=-1, font_size=block.font_size)


class PageRangeError(ValueError):
    """A page range outside the document."""


def check_page_range(pages: tuple[int, int], page_count: int) -> None:
    """Raise ``PageRangeError`` unless ``pages`` is (first, last), 1-based, inclusive, within the
    document's ``page_count`` pages."""
    first, last = pages
    if not 1 <= first <= last <= page_count:
        raise PageRangeError(
            f"page range {first}-{last} is not within the document's pages 1-{page_count}"
        )


def extract_document(
    path: str | Path,
    config: ExtractionConfig | None = None,
    pages: tuple[int, int] | None = None,
) -> Document:
    """Extract the cleaned text blocks of a PDF, grouped into chapters.

    ``pages`` is (first, last), 1-based and inclusive: only those pages are read, blocks keep
    their page numbers in the whole PDF, and headers and footers are found among the pages
    read (``ExtractionStats.pages`` counts them). Warns (``UserWarning``) about pages that
    look scanned, without failing.
    """
    config = config or ExtractionConfig()
    path = Path(path)
    with pymupdf.open(path) as pdf:
        if pages is None:
            pages = (1, pdf.page_count)
        check_page_range(pages, pdf.page_count)
        first_page, last_page = pages
        n_pages = last_page - first_page + 1
        read = [pdf[number - 1] for number in range(first_page, last_page + 1)]
        raw = [block for page in read for block in read_page_blocks(page)]
        scanned = find_scanned_pages(read, config)
    for page in scanned:
        warnings.warn(
            f"{path.name}: page {page} has almost no text but has images; probably scanned",
            stacklevel=2,
        )

    blocks = merge_continuations([piece for block in raw for piece in normalise_block(block)])
    pipeline = _Pipeline(blocks)
    blocks_read = len(blocks)
    word_counts = document_word_counts(blocks)
    is_word = word_checker(frozenset(word_counts))

    repeated = find_repeated(blocks, n_pages, config)
    pipeline.drop(lambda block: drop_reason(block, repeated, config))

    references_page = None
    for i, block in enumerate(pipeline.blocks):
        if is_references_heading(block.text):
            references_page = block.page
            pipeline.dropped[AFTER_REFERENCES] += len(pipeline.blocks) - i
            pipeline.blocks = pipeline.blocks[:i]
            break

    last_page = references_page or last_page
    sections = _build_sections(pipeline, first_page, last_page, config, is_word)
    for index, section in enumerate(sections):
        kept = []
        for block in section.blocks:
            if block.text:
                kept.append(replace(block, section_index=index))
            else:
                pipeline.dropped[EMPTY] += 1
        section.blocks = kept

    stats = ExtractionStats(
        pages=n_pages,
        blocks_read=blocks_read,
        blocks_kept=sum(len(s.blocks) for s in sections),
        dropped={reason: pipeline.dropped[reason] for reason in DROP_REASONS},
        scanned_pages=scanned,
        references_page=references_page,
    )
    return Document(
        source_path=str(path), sections=sections, stats=stats, word_counts=dict(word_counts)
    )

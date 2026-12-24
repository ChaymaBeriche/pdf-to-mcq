"""Data structures shared between pipeline stages."""

from dataclasses import dataclass, field


@dataclass
class Block:
    """A cleaned layout block: a slide title, a bullet, a paragraph...

    Attributes:
        text: the block's lines joined with spaces, after character and layout cleaning.
        page: 1-based page number.
        section_index: index of the block's section in ``Document.sections``.
        font_size: dominant font size of the block, in points.
    """

    text: str
    page: int
    section_index: int
    font_size: float = 0.0


@dataclass
class Section:
    """A chapter, or the whole document when it has no chapter headings."""

    title: str
    first_page: int
    last_page: int
    blocks: list[Block] = field(default_factory=list)


@dataclass
class ExtractionStats:
    """What extraction kept and dropped.

    ``blocks_read`` counts blocks after layout splitting and merging, so
    ``blocks_read == blocks_kept + sum(dropped.values())``.
    """

    pages: int = 0
    blocks_read: int = 0
    blocks_kept: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    scanned_pages: list[int] = field(default_factory=list)
    references_page: int | None = None


@dataclass
class Document:
    """A PDF after extraction."""

    source_path: str
    sections: list[Section]
    stats: ExtractionStats

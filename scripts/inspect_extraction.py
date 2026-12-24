"""Run PDF extraction on every sample PDF, to check and tune it by eye.

Writes samples/extracted/<name>.txt (section markers, page numbers and kept text) and prints
a summary per file. samples/ is gitignored: the sample PDFs are private.

Usage: uv run python scripts/inspect_extraction.py
"""

import sys
from pathlib import Path

from mcqgen.extraction import extract_document
from mcqgen.schemas import Document

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "samples" / "pdfs"
OUT_DIR = ROOT / "samples" / "extracted"


def render(document: Document) -> str:
    """The kept text with section markers and page numbers."""
    lines = []
    for index, section in enumerate(document.sections):
        title = section.title or "(untitled)"
        lines.append(
            f"===== SECTION {index}: {title} (pages {section.first_page}-{section.last_page}) ====="
        )
        lines.extend(f"[p{block.page}] {block.text}" for block in section.blocks)
        lines.append("")
    return "\n".join(lines)


def summary(name: str, document: Document) -> str:
    stats = document.stats
    dropped = ", ".join(f"{reason}={n}" for reason, n in stats.dropped.items() if n)
    parts = [
        f"{name}: {stats.pages} pages, {len(document.sections)} sections, "
        f"{stats.blocks_kept}/{stats.blocks_read} blocks kept",
        f"  dropped: {dropped or 'none'}",
    ]
    if stats.references_page:
        parts.append(f"  stopped at References on page {stats.references_page}")
    if stats.scanned_pages:
        parts.append(f"  probably scanned pages: {stats.scanned_pages}")
    return "\n".join(parts)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"no PDF in {PDF_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pdf in pdfs:
        document = extract_document(pdf)
        (OUT_DIR / f"{pdf.stem}.txt").write_text(render(document), encoding="utf-8")
        print(summary(pdf.name, document))


if __name__ == "__main__":
    main()

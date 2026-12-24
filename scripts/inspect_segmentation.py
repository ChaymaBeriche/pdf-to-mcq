"""Run extraction and sentence segmentation on every sample PDF, to check and tune the filters.

Writes samples/segmented/<name>.txt (each sentence as KEEP or DROP(reason), with section
markers and page numbers) and prints a summary per file. samples/ is gitignored: the sample
PDFs are private.

Usage: uv run python scripts/inspect_segmentation.py
"""

import sys
from collections import Counter
from pathlib import Path

from mcqgen.extraction import extract_document
from mcqgen.schemas import Document, Sentence
from mcqgen.segmentation import DROP_REASONS, segment_document

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "samples" / "pdfs"
OUT_DIR = ROOT / "samples" / "segmented"


def render(document: Document, sentences: list[Sentence]) -> str:
    """One line per sentence, under its section's marker."""
    lines = []
    section_index = None
    for sentence in sentences:
        if sentence.section_index != section_index:
            section_index = sentence.section_index
            title = document.sections[section_index].title or "(untitled)"
            if lines:
                lines.append("")
            lines.append(f"===== SECTION {section_index}: {title} =====")
        label = "KEEP" if sentence.keep else f"DROP({sentence.drop_reason})"
        lines.append(f"[p{sentence.page}] {label:<22} {sentence.text}")
    return "\n".join(lines) + "\n"


def summary(name: str, sentences: list[Sentence]) -> str:
    kept = sum(sentence.keep for sentence in sentences)
    dropped = Counter(sentence.drop_reason for sentence in sentences if not sentence.keep)
    per_reason = ", ".join(f"{reason}={dropped[reason]}" for reason in DROP_REASONS)
    return (
        f"{name}: {len(sentences)} sentences, {kept} kept, {len(sentences) - kept} dropped\n"
        f"  dropped: {per_reason}"
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"no PDF in {PDF_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pdf in pdfs:
        document = extract_document(pdf)
        sentences = segment_document(document)
        (OUT_DIR / f"{pdf.stem}.txt").write_text(render(document, sentences), encoding="utf-8")
        print(summary(pdf.name, sentences))


if __name__ == "__main__":
    main()

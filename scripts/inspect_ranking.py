"""Run extraction, segmentation and ranking on every sample PDF, to check the ranking by eye.

Prints, for each PDF, how N questions are split across sections and the chosen sentences
with their scores; then, for the largest section of sample 3, the top 5 sentences by TF-IDF
alone, by centrality alone, and by combined relevance with MMR. samples/ is gitignored: the
sample PDFs are private.

Usage: uv run python scripts/inspect_ranking.py [N]
"""

import sys
import textwrap
from collections import Counter
from pathlib import Path

from mcqgen.extraction import extract_document
from mcqgen.ranking import rank_sentences, select
from mcqgen.schemas import Document, RankedSentence
from mcqgen.segmentation import segment_document

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "samples" / "pdfs"
COMPARED_PDF = "sample 3"
TOP = 5
WIDTH = 110


def scores(r: RankedSentence) -> str:
    return (
        f"tfidf={r.tfidf:.2f} ({r.tfidf_norm:.2f})  centrality={r.centrality:.2f} "
        f"({r.centrality_norm:.2f})  relevance={r.relevance:.2f}  "
        f"mmr={r.mmr_score:+.2f} rank={r.mmr_rank}"
    )


def show_text(text: str, indent: str) -> str:
    return textwrap.fill(text, WIDTH, initial_indent=indent, subsequent_indent=indent)


def show_selection(name: str, document: Document, ranked: list[RankedSentence], n: int) -> None:
    kept = Counter(r.sentence.section_index for r in ranked)
    chosen = select(ranked, n)
    given = Counter(r.sentence.section_index for r in chosen)
    print(f"\n{'=' * WIDTH}\n{name}: N={n}, {sum(kept.values())} kept sentences")
    print("Allocation (section: kept -> questions)")
    for index in sorted(kept):
        title = document.sections[index].title or "(untitled)"
        print(f"  {index:>2} {title[:60]:<60} {kept[index]:>4} -> {given[index]}")
    print("Chosen sentences  [score (normalised within section)]")
    for r in chosen:
        print(f"  S{r.sentence.section_index} p{r.sentence.page}  {scores(r)}")
        print(show_text(r.sentence.text, "      "))


def show_comparison(document: Document, ranked: list[RankedSentence]) -> None:
    section = Counter(r.sentence.section_index for r in ranked).most_common(1)[0][0]
    items = [r for r in ranked if r.sentence.section_index == section]
    title = document.sections[section].title or "(untitled)"
    orders = {
        "TF-IDF only": sorted(items, key=lambda r: -r.tfidf)[:TOP],
        "centrality only": sorted(items, key=lambda r: -r.centrality)[:TOP],
        "combined + MMR": sorted(items, key=lambda r: r.mmr_rank)[:TOP],
    }
    print(
        f"\n{'=' * WIDTH}\n{COMPARED_PDF}, largest section {section} ({title}, {len(items)} kept)"
    )
    for rank in range(TOP):
        print(f"\n#{rank + 1}")
        for label, order in orders.items():
            r = order[rank]
            value = {
                "TF-IDF only": f"tfidf={r.tfidf:.2f}",
                "centrality only": f"centrality={r.centrality:.2f}",
                "combined + MMR": f"relevance={r.relevance:.2f} mmr={r.mmr_score:+.2f}",
            }[label]
            print(f"  {label:<16} {value}")
            print(show_text(r.sentence.text, "      "))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"no PDF in {PDF_DIR}")
    compared = None
    for pdf in pdfs:
        document = extract_document(pdf)
        ranked = rank_sentences(segment_document(document))
        show_selection(pdf.name, document, ranked, n)
        if pdf.stem == COMPARED_PDF:
            compared = (document, ranked)
    if compared:
        show_comparison(*compared)


if __name__ == "__main__":
    main()

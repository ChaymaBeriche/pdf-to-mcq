"""Run extraction, segmentation, ranking and answer extraction on every sample PDF.

For each PDF, prints the N selected sentences with the chosen answer in [brackets], its
type, source, score and reasons, and the alternatives. At the end, prints per PDF how many
selected sentences got an entity answer, a CONCEPT answer or none, and the size of the answer
pool per type. samples/ is gitignored: the sample PDFs are private.

Usage: uv run python scripts/inspect_answers.py [N] [PDF name filter]
"""

import sys
import textwrap
from collections import Counter
from pathlib import Path

from mcqgen.answers import CONCEPT, NER, extract_answers
from mcqgen.extraction import extract_document
from mcqgen.ranking import rank_sentences, select
from mcqgen.schemas import AnswerExtraction, AnswerSpan
from mcqgen.segmentation import segment_document

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "samples" / "pdfs"
WIDTH = 110


def describe(answer: AnswerSpan) -> str:
    return (
        f"{answer.text!r}  {answer.answer_type}/{answer.source}  score={answer.score:.2f}  "
        f"({', '.join(answer.reasons)})"
    )


def show(name: str, extraction: AnswerExtraction) -> None:
    print(f"\n{'=' * WIDTH}\n{name}: {len(extraction.answers)} selected sentences")
    for number, item in enumerate(extraction.answers, 1):
        sentence = item.ranked.sentence
        answer = item.answer
        text = sentence.text
        if answer is not None:
            text = (
                f"{text[: answer.start]}[{answer.answer_type}: {answer.text}]{text[answer.end :]}"
            )
        print(f"\n{number:>2}. S{sentence.section_index} p{sentence.page}")
        print(textwrap.fill(text, WIDTH, initial_indent="    ", subsequent_indent="    "))
        if answer is None:
            print("    -> no answer")
            continue
        print(f"    -> {describe(answer)}")
        for alternative in item.alternatives:
            print(f"       alt: {describe(alternative)}")


def summary(results: list[tuple[str, AnswerExtraction]]) -> None:
    print(f"\n{'=' * WIDTH}\nSUMMARY")
    for name, extraction in results:
        sources = Counter(
            "none"
            if item.answer is None
            else ("concept" if item.answer.answer_type == CONCEPT else item.answer.source)
            for item in extraction.answers
        )
        print(
            f"\n{name}: {len(extraction.answers)} selected  "
            f"NER={sources[NER]}  CONCEPT={sources['concept']}  no answer={sources['none']}"
        )
        sizes = sorted(extraction.pool.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        print("  pool: " + ", ".join(f"{label}={len(entries)}" for label, entries in sizes))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    pdfs = [pdf for pdf in sorted(PDF_DIR.glob("*.pdf")) if only in pdf.stem]
    if not pdfs:
        sys.exit(f"no PDF in {PDF_DIR}")
    results = []
    for pdf in pdfs:
        sentences = segment_document(extract_document(pdf))
        selected = select(rank_sentences(sentences), n)
        extraction = extract_answers(sentences, selected)
        show(pdf.name, extraction)
        results.append((pdf.name, extraction))
    summary(results)


if __name__ == "__main__":
    main()

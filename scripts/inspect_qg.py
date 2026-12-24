"""Run the whole pipeline on every sample PDF and print the generated questions.

Extraction -> segmentation -> ranking (N questions) -> answers -> question generation. For
each question, prints the answer, the question and the window the model saw (shortened
around the answer). At the end, prints per PDF how many questions there are, how many
contain their own answer text (answer leak), and how many contain a bare pronoun ("it",
"they", "this", "these" used as a pronoun, not as a determiner) that may be unclear without
the window. samples/ is gitignored: the sample PDFs are private.

Usage: uv run python scripts/inspect_qg.py [N] [PDF name filter]
"""

import re
import sys
import textwrap
from pathlib import Path

from mcqgen.answers import extract_answers
from mcqgen.extraction import extract_document
from mcqgen.qg import QuestionGenerator, build_input
from mcqgen.ranking import rank_sentences, select
from mcqgen.schemas import GeneratedQuestion
from mcqgen.segmentation import load_nlp, segment_document

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "samples" / "pdfs"
WIDTH = 110
WINDOW_CHARS = 200
UNCLEAR_PRONOUNS = frozenset({"it", "they", "this", "these"})


def shorten(question: GeneratedQuestion, limit: int = WINDOW_CHARS) -> str:
    """About ``limit`` characters of the window, centred on the answer, answer in [brackets]."""
    window, start = question.window, question.window_answer_start
    end = start + len(question.answer.text)
    marked = f"{window[:start]}[{window[start:end]}]{window[end:]}"
    if len(marked) <= limit:
        return marked
    centre = start + (end - start) // 2
    left = max(0, min(centre - limit // 2, len(marked) - limit))
    text = marked[left : left + limit]
    return ("…" if left > 0 else "") + text + ("…" if left + limit < len(marked) else "")


def leaks(question: GeneratedQuestion) -> bool:
    """The answer text appears in the question as whole words, case ignored."""
    pattern = rf"(?<!\w){re.escape(question.answer.text)}(?!\w)"
    return re.search(pattern, question.question, re.IGNORECASE) is not None


def has_bare_pronoun(question: str) -> bool:
    return any(
        token.lower_ in UNCLEAR_PRONOUNS and token.pos_ == "PRON" for token in load_nlp()(question)
    )


def show(name: str, questions: list[GeneratedQuestion], skipped: int) -> None:
    print(
        f"\n{'=' * WIDTH}\n{name}: {len(questions)} questions ({skipped} sentences without answer)"
    )
    for number, q in enumerate(questions, 1):
        flags = [
            flag
            for flag, on in (("LEAK", leaks(q)), ("PRONOUN", has_bare_pronoun(q.question)))
            if on
        ]
        where = f"S{q.sentence.section_index} p{q.sentence.page}"
        print(f"\n{number:>2}. {where}  answer: {q.answer.text!r} ({q.answer.answer_type})")
        print(f"    Q: {q.question}" + (f"   [{', '.join(flags)}]" if flags else ""))
        print(
            textwrap.fill(
                shorten(q), WIDTH, initial_indent="    window: ", subsequent_indent="            "
            )
        )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    pdfs = [pdf for pdf in sorted(PDF_DIR.glob("*.pdf")) if only in pdf.stem]
    if not pdfs:
        sys.exit(f"no PDF in {PDF_DIR}")
    generator = QuestionGenerator()
    print(f"Model: {generator.model_path} on {generator.device}")
    counts = []
    for pdf in pdfs:
        sentences = segment_document(extract_document(pdf))
        extraction = extract_answers(sentences, select(rank_sentences(sentences), n))
        items = [
            build_input(item.ranked.sentence, item.answer, sentences)
            for item in extraction.answers
            if item.answer is not None
        ]
        questions = generator.generate(items)
        show(pdf.name, questions, len(extraction.answers) - len(items))
        counts.append(
            (
                pdf.name,
                len(questions),
                sum(map(leaks, questions)),
                sum(has_bare_pronoun(q.question) for q in questions),
            )
        )
    print(f"\n{'=' * WIDTH}\nSUMMARY")
    print(f"  {'PDF':<16}{'questions':>10}{'answer leak':>13}{'bare pronoun':>14}")
    for name, total, leaked, pronoun in counts:
        print(f"  {name:<16}{total:>10}{leaked:>13}{pronoun:>14}")


if __name__ == "__main__":
    main()

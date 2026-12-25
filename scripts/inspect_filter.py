"""Run the whole pipeline with the question filter on every sample PDF and print the verdicts.

Extraction -> segmentation -> ranking (N questions) -> answers -> question generation ->
filter (with second chances) -> duplicate removal. For each question tried, prints
ACCEPT or REJECT(reason), the attempt, the question, our answer and, for questions that
reached the QA check, the QA model's answer, its score and the F1. At the end, prints per
PDF the filter's counts. samples/ is gitignored: the sample PDFs are private.

Usage: uv run python scripts/inspect_filter.py [N] [PDF name filter]
"""

import sys
from pathlib import Path

from mcqgen.answers import extract_answers
from mcqgen.extraction import extract_document
from mcqgen.filtering import (
    REASONS,
    FilterResult,
    FilterSummary,
    QAModel,
    SentenceOutcome,
    generate_and_filter,
    remove_duplicates,
    summarise,
)
from mcqgen.qg import QuestionGenerator
from mcqgen.ranking import rank_sentences, select
from mcqgen.segmentation import segment_document

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "samples" / "pdfs"
WIDTH = 110


def verdict(result: FilterResult) -> str:
    return "ACCEPT" if result.accepted else f"REJECT({result.reason})"


def show_result(result: FilterResult, indent: str) -> None:
    q = result.question
    print(f"{indent}{verdict(result):<24} attempt {result.attempt}")
    print(f"{indent}  Q: {q.question}")
    print(f"{indent}  answer: {q.answer.text!r} ({q.answer.answer_type})")
    if result.qa_score is not None:
        print(
            f"{indent}  QA: {result.qa_answer!r} (score {result.qa_score:.2f}, F1 {result.f1:.2f})"
        )


def show(name: str, outcomes: list[SentenceOutcome]) -> None:
    print(f"\n{'=' * WIDTH}\n{name}: {len(outcomes)} selected sentences")
    for number, outcome in enumerate(outcomes, 1):
        sentence = outcome.answers.ranked.sentence
        where = f"S{sentence.section_index} p{sentence.page} rank {outcome.answers.ranked.mmr_rank}"
        print(f"\n{number:>2}. {where}")
        if not outcome.attempts:
            print("    (no answer: no question)")
        for result in outcome.attempts:
            show_result(result, "    ")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    pdfs = [pdf for pdf in sorted(PDF_DIR.glob("*.pdf")) if only in pdf.stem]
    if not pdfs:
        sys.exit(f"no PDF in {PDF_DIR}")
    generator = QuestionGenerator()
    qa = QAModel()
    summaries: list[tuple[str, FilterSummary]] = []
    for pdf in pdfs:
        sentences = segment_document(extract_document(pdf))
        extraction = extract_answers(sentences, select(rank_sentences(sentences), n))
        outcomes = generate_and_filter(extraction.answers, sentences, generator.generate, qa)
        remove_duplicates(outcomes)
        show(pdf.name, outcomes)
        summaries.append((pdf.name, summarise(outcomes)))
    print(f"\nQG model: {generator.model_path} on {generator.device}")
    print(f"QA model: {qa.model_name} on {qa.device}")

    print(f"\n{'=' * WIDTH}\nSUMMARY (rejections by reason are of first attempts)")
    reasons = REASONS[:-1]
    header = ["before", "accepted 1st", "recovered", *reasons, "duplicates", "final"]
    print(f"  {'PDF':<14}" + "".join(f"{h:>15}" for h in header))
    for name, s in summaries:
        row = [
            s.questions,
            s.accepted_first,
            s.recovered,
            *(s.rejected_first[r] for r in reasons),
            s.duplicates,
            s.final,
        ]
        print(f"  {name:<14}" + "".join(f"{v:>15}" for v in row))


if __name__ == "__main__":
    main()

"""Run the whole pipeline to finished MCQs on every sample PDF and print them.

Runs ``Pipeline`` without over-generation (settings from configs/pipeline.toml): extraction
-> segmentation -> ranking (N questions) -> answers -> question generation -> filter
(second chances, duplicates) -> distractors. For each MCQ, prints the question and its
shuffled options, the correct one marked with *, each distractor with its similarity to the
answer and where it came from. For each question dropped for want of distractors, prints
why its pool candidates were rejected. At the end, prints per PDF the MCQs produced, the
questions dropped, and how many distractors came from the pool or were generated. samples/
is gitignored: the sample PDFs are private.

Usage: uv run python scripts/inspect_distractors.py [N] [PDF name filter]
"""

import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

from mcqgen.config import load_config
from mcqgen.distractors import GENERATED, POOL, DistractorOutcome
from mcqgen.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "samples" / "pdfs"
WIDTH = 110
LETTERS = "ABCDEFGH"


def show(name: str, outcomes: list[DistractorOutcome]) -> None:
    print(f"\n{'=' * WIDTH}\n{name}: {len(outcomes)} accepted questions")
    for number, outcome in enumerate(outcomes, 1):
        q = outcome.result.question
        where = f"S{q.sentence.section_index} p{q.sentence.page}"
        print(f"\n{number:>2}. {where}  [{q.answer.answer_type}]  {q.question}")
        if outcome.mcq is None:
            reasons = Counter(v.reason for v in outcome.candidates)
            detail = ", ".join(f"{r}: {c}" for r, c in reasons.most_common()) or "no candidate"
            print(f"    DROPPED ({outcome.reason}); answer {q.answer.text!r}; candidates: {detail}")
            continue
        mcq = outcome.mcq
        similarity = {d.text: d for d in mcq.distractors}
        for i, option in enumerate(mcq.options):
            if i == mcq.correct_index:
                print(f"    {LETTERS[i]}) * {option}")
            else:
                d = similarity[option]
                print(f"    {LETTERS[i]})   {option:<55} sim {d.similarity:.2f}  ({d.source})")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    only = sys.argv[2] if len(sys.argv) > 2 else ""
    pdfs = [pdf for pdf in sorted(PDF_DIR.glob("*.pdf")) if only in pdf.stem]
    if not pdfs:
        sys.exit(f"no PDF in {PDF_DIR}")
    config = load_config()
    # Exactly N candidates, every one shown: no over-generation.
    pipeline = Pipeline(replace(config, quiz=replace(config.quiz, oversample=1.0)))
    rows = []
    for pdf in pdfs:
        results = pipeline.run(pdf, n).results
        show(pdf.name, results)
        sources = Counter(d.source for r in results if r.mcq for d in r.mcq.distractors)
        mcqs = sum(r.mcq is not None for r in results)
        rows.append((pdf.name, len(results), mcqs, len(results) - mcqs, sources))

    print(f"\n{'=' * WIDTH}\nSUMMARY")
    header = ["accepted", "MCQs", "dropped", "from pool", "generated"]
    print(f"  {'PDF':<14}" + "".join(f"{h:>12}" for h in header))
    for name, accepted, mcqs, dropped, sources in rows:
        values = [accepted, mcqs, dropped, sources[POOL], sources[GENERATED]]
        print(f"  {name:<14}" + "".join(f"{v:>12}" for v in values))


if __name__ == "__main__":
    main()

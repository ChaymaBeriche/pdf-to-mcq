"""Measure the QA decoding (filtering.QAModel / best_span) on human-written SQuAD questions.

Takes examples from the window test split, recovers the plain window and the gold answer
from ``input_text`` (task prefix and <hl> markers removed; the answer is the highlighted
text) and asks the QA model ``target_text`` about the window. The questions are answerable
by construction, so a correct decoding scores high and almost never predicts "no answer".

The window is rebuilt with single spaces around the answer, as ``highlight_answer`` wrote
it ("( 1903 )" for "(1903)"); this changes no word.

Usage: uv run python scripts/check_qa_decoding.py [N] [seed]
"""

import sys
from pathlib import Path

from datasets import load_from_disk

from mcqgen.filtering import QAModel, normalise_answer, token_f1
from mcqgen.qg_format import HL_TOKEN, TASK_PREFIX

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "window"
SHOWN_FAILURES = 10


def recover(input_text: str) -> tuple[str, str]:
    """The plain window and the highlighted answer of a model input."""
    if not input_text.startswith(TASK_PREFIX):
        raise ValueError(f"missing task prefix: {input_text[:40]!r}")
    parts = input_text.removeprefix(TASK_PREFIX).split(HL_TOKEN)
    if len(parts) != 3:
        raise ValueError(f"expected two {HL_TOKEN} markers, found {len(parts) - 1}")
    before, answer, after = (part.strip() for part in parts)
    window = " ".join(part for part in (before, answer, after) if part)
    return window, answer


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
    rows = load_from_disk(str(DATA))["test"].shuffle(seed=seed).select(range(n))

    windows, golds = zip(*(recover(row["input_text"]) for row in rows), strict=True)
    questions = list(rows["target_text"])
    mismatched = sum(g != a.strip() for g, a in zip(golds, rows["answer_text"], strict=True))

    qa = QAModel()
    predictions = qa.answer(list(zip(questions, windows, strict=True)))

    exact, f1s, failures = 0, [], []
    for question, gold, prediction in zip(questions, golds, predictions, strict=True):
        predicted = prediction.answer or ""
        f1 = token_f1(predicted, gold)
        exact += normalise_answer(predicted) == normalise_answer(gold)
        f1s.append(f1)
        if f1 < 0.5:
            failures.append((question, gold, prediction.answer, prediction.score, f1))
    no_answer = sum(p.answer is None for p in predictions)

    print(f"QA model: {qa.model_name} on {qa.device}")
    print(f"Examples: {n} from {DATA.name}/test, seed {seed}")
    print(f"Highlighted text differing from answer_text: {mismatched}")
    print(f"Exact match:         {100 * exact / n:6.2f}%")
    print(f"Mean F1:             {100 * sum(f1s) / n:6.2f}%")
    print(f"'No answer':         {100 * no_answer / n:6.2f}% ({no_answer})")
    print(f"F1 < 0.5:            {len(failures)}")
    print(f"\nFirst {min(SHOWN_FAILURES, len(failures))} examples with F1 < 0.5:")
    for question, gold, predicted, score, f1 in failures[:SHOWN_FAILURES]:
        print(f"\n  Q:    {question}")
        print(f"  gold: {gold!r}")
        print(f"  pred: {predicted!r} (score {score:.2f}, F1 {f1:.2f})")


if __name__ == "__main__":
    main()

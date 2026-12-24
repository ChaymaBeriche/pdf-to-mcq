"""Blind evaluation of the ranking methods on one section of a PDF, labelled by hand.

make: take the top-k sentences of a section by TF-IDF only, by centrality only and by
combined relevance + MMR, shuffle their union and write it to samples/blind/<pdf>_s<i>.md
with an empty "Label:" line per sentence and nothing that tells which method chose it. The
key (sentence number -> methods) goes to samples/blind/<pdf>_s<i>.key.json: do not open it
before labelling.

score: read the labels (G = good, J = junk), join them with the key, and print each method's
precision@k and how many sentences each pair of methods shared.

samples/ is gitignored: the sample PDFs and the labels are private.

Usage:
    uv run python scripts/blind_ranking_eval.py make --pdf "samples/pdfs/sample 3.pdf" \\
        --section 0 --k 10 --seed 42
    uv run python scripts/blind_ranking_eval.py score --labels "samples/blind/sample 3_s0.md"
"""

import argparse
import json
import random
import re
import sys
from itertools import combinations
from pathlib import Path

from mcqgen.ranking import META_DISCOURSE
from mcqgen.schemas import RankedSentence

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "samples" / "blind"
METHODS = ("tfidf", "centrality", "combined_mmr")
LABELS = ("G", "J")

_HEADING = re.compile(r"^##\s+(\d+)\s*$")
_LABEL = re.compile(r"^Label:\s*(.*?)\s*$", re.IGNORECASE)


# --- make ------------------------------------------------------------------------------------


def top_k_by_method(items: list[RankedSentence], k: int) -> dict[str, list[RankedSentence]]:
    """Each method's top k among one section's ranked sentences; ties keep reading order.

    Meta-discourse sentences are never selectable, so no method may pick them; the pronoun
    penalty is part of combined relevance, so only combined + MMR feels it.
    """
    selectable = [r for r in items if META_DISCOURSE not in r.flags]
    by_position = sorted(selectable, key=lambda r: r.sentence.position)
    return {
        "tfidf": sorted(by_position, key=lambda r: -r.tfidf)[:k],
        "centrality": sorted(by_position, key=lambda r: -r.centrality)[:k],
        "combined_mmr": sorted(by_position, key=lambda r: r.mmr_rank)[:k],
    }


def blind_items(
    tops: dict[str, list[RankedSentence]], seed: int
) -> list[tuple[RankedSentence, list[str]]]:
    """The union of the methods' picks, shuffled, each with the methods that picked it."""
    methods: dict[int, list[str]] = {}
    sentences: dict[int, RankedSentence] = {}
    for method in METHODS:
        for r in tops[method]:
            methods.setdefault(r.sentence.position, []).append(method)
            sentences[r.sentence.position] = r
    positions = sorted(sentences)
    random.Random(seed).shuffle(positions)
    return [(sentences[p], methods[p]) for p in positions]


def render_sheet(pdf_name: str, section: int, items: list[tuple[RankedSentence, list[str]]]) -> str:
    lines = [
        f"# Blind ranking evaluation: {pdf_name}, section {section}",
        "",
        "Write G (good: worth a question) or J (junk: not worth a question) after each",
        '"Label:". The order is random and says nothing about how a sentence was chosen.',
        "",
    ]
    for number, (r, _) in enumerate(items, 1):
        lines += [f"## {number}", "", r.sentence.text, "", "Label:", ""]
    return "\n".join(lines)


def key_path(sheet: Path) -> Path:
    return sheet.with_name(f"{sheet.stem}.key.json")


def make(pdf: Path, section: int, k: int, seed: int, force: bool) -> Path:
    from mcqgen.extraction import extract_document
    from mcqgen.ranking import rank_sentences
    from mcqgen.segmentation import segment_document

    sheet = OUT_DIR / f"{pdf.stem}_s{section}.md"
    if sheet.exists() and not force:
        sys.exit(f"{sheet} exists and may hold labels; pass --force to overwrite it")
    ranked = rank_sentences(segment_document(extract_document(pdf)))
    items = [r for r in ranked if r.sentence.section_index == section]
    if not items:
        sys.exit(f"section {section} of {pdf.name} has no kept sentence")
    blind = blind_items(top_k_by_method(items, k), seed)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sheet.write_text(render_sheet(pdf.name, section, blind), encoding="utf-8")
    key = {
        "pdf": pdf.name,
        "section": section,
        "k": k,
        "seed": seed,
        "sentences": {
            str(number): {"methods": methods, "text": r.sentence.text}
            for number, (r, methods) in enumerate(blind, 1)
        },
    }
    key_path(sheet).write_text(json.dumps(key, indent=2, ensure_ascii=False), encoding="utf-8")
    return sheet


# --- score -----------------------------------------------------------------------------------


def parse_labels(text: str) -> dict[int, str]:
    """Sentence number -> label as written (uppercased; "" when left empty)."""
    labels: dict[int, str] = {}
    number = None
    for line in text.splitlines():
        if heading := _HEADING.match(line):
            number = int(heading.group(1))
        elif (label := _LABEL.match(line)) and number is not None:
            labels[number] = label.group(1).upper()
            number = None
    return labels


def check_labels(labels: dict[int, str], key: dict) -> list[str]:
    """Problems that prevent scoring: missing, invalid or unknown sentence labels."""
    expected = {int(number) for number in key["sentences"]}
    problems = [f"sentence {n}: no label" for n in sorted(expected - labels.keys())]
    problems += [
        f"sentence {n}: label {labels[n]!r} is not G or J"
        for n in sorted(expected & labels.keys())
        if labels[n] not in LABELS
    ]
    problems += [f"sentence {n}: not in the key" for n in sorted(labels.keys() - expected)]
    return problems


def score(labels: dict[int, str], key: dict) -> dict:
    """Per method: good count, number picked and precision@k; per pair: shared sentences."""
    k = key["k"]
    picked = {method: set() for method in METHODS}
    for number, entry in key["sentences"].items():
        for method in entry["methods"]:
            picked[method].add(int(number))
    methods = {
        method: {
            "good": sum(labels[n] == "G" for n in numbers),
            "picked": len(numbers),
            "precision": sum(labels[n] == "G" for n in numbers) / k,
        }
        for method, numbers in picked.items()
    }
    shared = {f"{a} & {b}": len(picked[a] & picked[b]) for a, b in combinations(METHODS, 2)}
    return {"k": k, "methods": methods, "shared": shared, "total": len(key["sentences"])}


def report(result: dict) -> str:
    k = result["k"]
    lines = [f"{result['total']} sentences labelled; precision@{k} = G among the method's top {k}"]
    for method, stats in result["methods"].items():
        note = "" if stats["picked"] == k else f" (only {stats['picked']} picked)"
        lines.append(
            f"  {method:<13} {stats['good']:>2}/{k} G  precision@{k} = {stats['precision']:.2f}"
            f"{note}"
        )
    lines.append("Shared sentences")
    lines += [f"  {pair:<26} {count}" for pair, count in result["shared"].items()]
    return "\n".join(lines)


def score_file(sheet: Path) -> str:
    key = json.loads(key_path(sheet).read_text(encoding="utf-8"))
    labels = parse_labels(sheet.read_text(encoding="utf-8"))
    if problems := check_labels(labels, key):
        sys.exit("cannot score:\n  " + "\n  ".join(problems))
    return report(score(labels, key))


# --- CLI -------------------------------------------------------------------------------------


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make_parser = commands.add_parser("make", help="write a blind labelling sheet and its key")
    make_parser.add_argument("--pdf", type=Path, required=True)
    make_parser.add_argument("--section", type=int, required=True)
    make_parser.add_argument("--k", type=int, default=10)
    make_parser.add_argument("--seed", type=int, default=42)
    make_parser.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    score_parser = commands.add_parser("score", help="score a labelled sheet against its key")
    score_parser.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "make":
        sheet = make(args.pdf, args.section, args.k, args.seed, args.force)
        print(f"sheet: {sheet}\nkey (do not open before labelling): {key_path(sheet)}")
    else:
        print(score_file(args.labels))


if __name__ == "__main__":
    main()

"""Paired bootstrap test between two evaluation runs scored on the same questions.

Each sample draws question ids with replacement and scores both runs on the same draw, for the
mean sentence-level ROUGE-L and the corpus SacreBLEU. Reads the predictions.jsonl files written
by evaluate_model.py and saves results/significance__<A>__vs__<B>.json.

Usage: uv run python training/significance.py --a results/<run A> --b results/<run B>
           [--samples 10000] [--seed 42]
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sacrebleu.metrics import BLEU
from tqdm.auto import tqdm

CHUNK = 250  # Samples drawn at once: a chunk holds CHUNK x n_questions counts.
CONFIDENCE = 95
METRIC_NAMES = {"rougeL": "ROUGE-L", "bleu": "SacreBLEU"}


def load_predictions(folder: Path) -> dict[str, dict[str, Any]]:
    """Return the rows of a run's predictions.jsonl by question id.

    Raises:
        ValueError: if a question id appears twice.
    """
    rows: dict[str, dict[str, Any]] = {}
    with (folder / "predictions.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["id"] in rows:
                raise ValueError(f"question id {row['id']} appears twice in {folder}")
            rows[row["id"]] = row
    return rows


def shared_ids(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """Return the question ids in sorted order, so that the rows of both runs line up.

    Raises:
        ValueError: if the two runs were not scored on the same questions.
    """
    if a.keys() != b.keys():
        raise ValueError(
            f"the runs are not scored on the same questions: {len(a.keys() - b.keys()):,} ids "
            f"are only in A and {len(b.keys() - a.keys()):,} only in B. Evaluate both with "
            "--common-ids."
        )
    return sorted(a)


def bleu_statistics(bleu: BLEU, predictions: list[str], references: list[str]) -> np.ndarray:
    """Return SacreBLEU's sufficient statistics, one row per sentence.

    Summed over any set of sentences, they give the corpus BLEU of that set exactly.
    """
    return np.array(bleu._extract_corpus_statistics(predictions, [references]), dtype=np.int64)


def corpus_bleu(bleu: BLEU, statistics: np.ndarray) -> float:
    """Return the corpus BLEU of summed statistics."""
    return float(bleu._compute_score_from_stats([int(value) for value in statistics]).score)


def summarize(a: float, b: float, differences: np.ndarray) -> dict[str, Any]:
    """Describe the observed scores and the bootstrap distribution of A minus B."""
    tail = (100 - CONFIDENCE) / 2
    low, high = np.percentile(differences, [tail, 100 - tail])
    return {
        "a": a,
        "b": b,
        "difference": a - b,
        f"ci{CONFIDENCE}": [float(low), float(high)],
        "a_better_fraction": float(np.mean(differences > 0)),
        "b_better_fraction": float(np.mean(differences < 0)),
        "tie_fraction": float(np.mean(differences == 0)),
    }


def paired_bootstrap(
    a: dict[str, dict[str, Any]], b: dict[str, dict[str, Any]], samples: int, seed: int
) -> dict[str, dict[str, Any]]:
    """Compare two runs on resampled questions; return the summary of each metric."""
    ids = shared_ids(a, b)
    bleu = BLEU()  # The defaults of evaluate's sacrebleu metric: 13a tokens, exp smoothing.
    rouge = {name: np.array([run[i]["rougeL"] for i in ids]) for name, run in (("a", a), ("b", b))}
    stats = {
        name: bleu_statistics(
            bleu, [run[i]["prediction"] for i in ids], [run[i]["reference"] for i in ids]
        )
        for name, run in (("a", a), ("b", b))
    }

    rng = np.random.default_rng(seed)
    n = len(ids)
    differences = {metric: np.empty(samples) for metric in METRIC_NAMES}
    for start in tqdm(range(0, samples, CHUNK), desc="Bootstrap", leave=False):
        size = min(CHUNK, samples - start)
        draws = rng.integers(0, n, size=(size, n))
        # How many times each question is drawn: scoring with these weights is scoring the draw.
        counts = np.stack([np.bincount(draw, minlength=n) for draw in draws])
        part = slice(start, start + size)
        differences["rougeL"][part] = counts @ (rouge["a"] - rouge["b"]) / n
        sums_a, sums_b = counts @ stats["a"], counts @ stats["b"]
        differences["bleu"][part] = [
            corpus_bleu(bleu, sum_a) - corpus_bleu(bleu, sum_b)
            for sum_a, sum_b in zip(sums_a, sums_b, strict=True)
        ]

    observed = {
        "rougeL": (float(rouge["a"].mean()), float(rouge["b"].mean())),
        "bleu": (corpus_bleu(bleu, stats["a"].sum(0)), corpus_bleu(bleu, stats["b"].sum(0))),
    }
    return {metric: summarize(*observed[metric], differences[metric]) for metric in METRIC_NAMES}


def conclusion(metric: str, summary: dict[str, Any]) -> str:
    """Describe one metric's result in one line."""
    low, high = summary[f"ci{CONFIDENCE}"]
    if low > 0:
        verdict = "A is significantly better"
    elif high < 0:
        verdict = "B is significantly better"
    else:
        verdict = "no significant difference"
    ties = summary["tie_fraction"]
    tie_note = f" (ties in {ties:.1%})" if ties else ""
    return (
        f"{METRIC_NAMES[metric]}: A {summary['a']:.2f} vs B {summary['b']:.2f}, difference "
        f"{summary['difference']:+.2f}. A is better in {summary['a_better_fraction']:.1%} of "
        f"samples{tie_note}; {CONFIDENCE}% CI of the difference [{low:+.2f}, {high:+.2f}]: "
        f"{verdict}."
    )


def positive_int(value: str) -> int:
    """Parse a command-line integer greater than zero."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"{value} is not a positive number")
    return number


def main(argv: Sequence[str] | None = None) -> None:
    """Run the test, print one conclusion per metric and save the result."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", type=Path, required=True, help="results folder of run A")
    parser.add_argument("--b", type=Path, required=True, help="results folder of run B")
    parser.add_argument("--samples", type=positive_int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results"), help="results folder")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

    try:
        a, b = load_predictions(args.a), load_predictions(args.b)
        summaries = paired_bootstrap(a, b, args.samples, args.seed)
    except ValueError as error:
        sys.exit(f"ERROR: {error}")

    print(f"A = {args.a.name}\nB = {args.b.name}")
    print(f"{len(a):,} questions, {args.samples:,} paired bootstrap samples, seed {args.seed}\n")
    for metric, summary in summaries.items():
        print(conclusion(metric, summary))

    result = {
        "a": args.a.as_posix(),
        "b": args.b.as_posix(),
        "n_questions": len(a),
        "samples": args.samples,
        "seed": args.seed,
        "metrics": summaries,
    }
    output = args.out / f"significance__{args.a.name}__vs__{args.b.name}.json"
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    output.write_text(text, encoding="utf-8", newline="\n")
    print(f"\nSaved to {output.as_posix()}")


if __name__ == "__main__":
    main()

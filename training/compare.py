"""Gather the metrics of every evaluation run into one markdown table per metric.

Reads results/*/metrics.json (written by evaluate_model.py), prints the tables and saves them to
results/comparison.md. Rows are models, columns are the input type of the test data.

Usage: uv run python training/compare.py [--results results/]
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Metric keys of metrics.json, with the names shown in the tables.
METRIC_NAMES = {"bleu": "SacreBLEU", "rougeL": "ROUGE-L", "meteor": "METEOR"}
# Input types shown first, in this order; any other one follows alphabetically.
INPUT_TYPES = ("window", "paragraph")


def load_runs(results_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Return the full runs, and the folder names of the runs skipped because of --limit.

    Raises:
        ValueError: if two full runs score the same model on the same data.
    """
    runs, skipped, seen = [], [], {}
    for path in sorted(results_dir.glob("*/metrics.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["limit"] is not None:
            skipped.append(path.parent.name)
            continue
        key = (run["model"], run["data"])
        if key in seen:
            raise ValueError(
                f"{seen[key]} and {path.parent.name} both score {key[0]} on {key[1]}: "
                "move one of them out of the results folder"
            )
        seen[key] = path.parent.name
        runs.append(run)
    return runs, skipped


def column_order(names: set[str]) -> list[str]:
    """Return the input types in display order."""
    known = [name for name in INPUT_TYPES if name in names]
    return known + sorted(names - set(INPUT_TYPES))


def question_sets_note(runs: Sequence[dict[str, Any]]) -> str:
    """Say whether every cell was scored on exactly the same questions."""
    if len({run["question_ids_sha256"] for run in runs}) == 1:
        common = " (--common-ids)" if runs[0]["common_ids"] else ""
        return f"All cells are scored on the same {runs[0]['n_examples']:,} questions{common}."
    sizes = ", ".join(f"{run['model']} on {run['data']}: {run['n_examples']:,}" for run in runs)
    return (
        "**Warning: the cells are not scored on the same questions**, so they are not directly "
        f"comparable. Rerun with --common-ids. Questions per cell: {sizes}."
    )


def comparison_markdown(runs: Sequence[dict[str, Any]]) -> str:
    """Build the markdown: a note on the question sets, then one table per metric.

    A model that was not evaluated on an input type gets a dash in that column.
    """
    if not runs:
        return "No evaluation results found.\n"
    scores = {(run["model"], run["data"]): run["metrics"] for run in runs}
    models = sorted({run["model"] for run in runs})
    columns = column_order({run["data"] for run in runs})

    lines = ["# Evaluation results", "", question_sets_note(runs), ""]
    for key, name in METRIC_NAMES.items():
        lines += [f"## {name}", "", "| Model | " + " | ".join(columns) + " |"]
        lines.append("|---|" + "---:|" * len(columns))
        for model in models:
            cells = [
                f"{scores[model, data][key]:.2f}" if (model, data) in scores else "-"
                for data in columns
            ]
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    """Print the comparison tables and save them next to the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"), help="results folder")
    args = parser.parse_args(argv)

    runs, skipped = load_runs(args.results)
    text = comparison_markdown(runs)
    print(text)
    if skipped:
        print(f"Skipped {len(skipped)} run(s) made with --limit: {', '.join(skipped)}")
    output = args.results / "comparison.md"
    args.results.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8", newline="\n")
    print(f"Saved to {output}")


if __name__ == "__main__":
    main()

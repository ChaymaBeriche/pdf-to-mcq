"""Command line: ``mcqgen generate <pdf> --n 20 --pages 10-25 --format gift --out quiz.gift``."""

import logging
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mcqgen.config import DEFAULT_CONFIG_PATH, ConfigError, PipelineConfig, load_config
from mcqgen.export import ExportFormat, export
from mcqgen.extraction import PageRangeError
from mcqgen.schemas import SURPLUS, Quiz

if TYPE_CHECKING:
    from mcqgen.pipeline import Pipeline

app = typer.Typer(
    help="Generate multiple-choice questions from a PDF.",
    no_args_is_help=True,
    add_completion=False,
)

_PAGE_RANGE = re.compile(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?")


def parse_page_range(text: str) -> tuple[int, int]:
    """Parse "10-25" as (10, 25) and "12" as (12, 12): 1-based, inclusive."""
    match = _PAGE_RANGE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid page range {text!r}: expected FIRST-LAST, e.g. 10-25")
    first = int(match[1])
    last = int(match[2]) if match[2] is not None else first
    if first < 1 or last < first:
        raise ValueError(
            f"invalid page range {text!r}: pages start at 1 and FIRST must not exceed LAST"
        )
    return first, last


# Progress bars and notices of the model libraries, hidden unless --verbose. The Hugging
# Face libraries read these when imported, which happens when the models are first loaded.
QUIET_ENV = {
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "HF_HUB_VERBOSITY": "error",
    "TRANSFORMERS_VERBOSITY": "error",
    "TRANSFORMERS_NO_ADVISORY_WARNINGS": "1",
}
QUIET_LOGGERS = ("sentence_transformers",)


def quiet_libraries() -> None:
    for name, value in QUIET_ENV.items():
        os.environ.setdefault(name, value)
    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)


def make_pipeline(config: PipelineConfig, verbose: bool = False) -> "Pipeline":
    """The pipeline the CLI runs (tests replace it with a fake)."""
    if not verbose:
        quiet_libraries()
    from mcqgen.pipeline import Pipeline  # imported here so that --help stays quick

    return Pipeline(config, show_progress=verbose)


class StageTimer:
    """Prints each stage as it starts and keeps how long each took."""

    def __init__(self) -> None:
        self.durations: dict[str, float] = {}
        self._current: str | None = None
        self._started = time.perf_counter()

    def __call__(self, stage: str, fraction: float) -> None:
        now = time.perf_counter()
        if self._current is not None:
            self.durations[self._current] = now - self._started
        self._current, self._started = stage, now
        if stage != "done":
            typer.echo(f"  [{fraction:4.0%}] {stage}...")


def summary(quiz: Quiz, durations: dict[str, float]) -> str:
    s, m = quiz.stats, quiz.metadata
    pages = f"pages {m.page_range[0]}-{m.page_range[1]}" if m.page_range else "all pages"
    # Surplus MCQs were built fine, just not among the best-ranked: not a drop.
    surplus = s.dropped.get(SURPLUS, 0)
    dropped = (
        ", ".join(f"{reason} {n}" for reason, n in s.dropped.items() if reason != SURPLUS) or "none"
    )
    lines = [
        "Summary",
        f"  source          {m.source} ({pages}, {s.pages} read)",
        f"  sentences       {s.sentences_total} found, {s.sentences_kept} kept",
        f"  candidates      {s.selected} sentences selected for {s.requested} requested, "
        f"{s.with_answers} with an answer",
        f"  questions       {s.questions_generated} generated: {s.accepted_first} accepted "
        f"first, {s.recovered} recovered, {s.duplicates} duplicates -> {s.accepted} accepted",
        f"  MCQs            {s.mcqs} of {s.requested} requested "
        f"({s.mcqs + surplus} built, {surplus} surplus)",
        f"  dropped         {dropped}",
    ]
    if durations:
        timings = ", ".join(f"{stage} {seconds:.1f}s" for stage, seconds in durations.items())
        lines.append(f"  time            {sum(durations.values()):.1f}s ({timings})")
    return "\n".join(lines)


@app.callback()
def main() -> None:
    """Generate multiple-choice questions from a PDF."""


@app.command()
def generate(
    pdf: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="The PDF.")
    ],
    n: Annotated[int, typer.Option("--n", min=1, help="Questions to generate (at most).")] = 20,
    pages: Annotated[
        str | None,
        typer.Option(help="Pages to read, 1-based and inclusive, e.g. 10-25. Default: all."),
    ] = None,
    fmt: Annotated[ExportFormat, typer.Option("--format", help="Output format.")] = (
        ExportFormat.JSON
    ),
    out: Annotated[
        Path | None,
        typer.Option(help="Output file. Default: the PDF's name with the format's extension."),
    ] = None,
    config: Annotated[
        Path, typer.Option(help="Pipeline configuration (TOML).")
    ] = DEFAULT_CONFIG_PATH,
    verbose: Annotated[
        bool, typer.Option("--verbose", help="Show the model libraries' progress bars and logs.")
    ] = False,
) -> None:
    """Generate a quiz from a PDF and write it as JSON, CSV or Moodle GIFT."""
    try:
        page_range = parse_page_range(pages) if pages is not None else None
    except ValueError as error:
        raise typer.BadParameter(str(error), param_hint="--pages") from None
    try:
        pipeline_config = load_config(config)
    except ConfigError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from None
    out = out or Path(f"{pdf.stem}.{fmt.value}")

    where = f"pages {page_range[0]}-{page_range[1]}" if page_range else "all pages"
    typer.echo(f"Generating up to {n} questions from {pdf.name} ({where})")
    timer = StageTimer()
    try:
        pipeline = make_pipeline(pipeline_config, verbose)
        quiz = pipeline.generate_quiz(pdf, n, page_range, progress=timer)
    except PageRangeError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from None

    typer.echo("")
    typer.echo(summary(quiz, timer.durations))
    if quiz.stats.shortfall:
        typer.echo(f"\nWarning: {quiz.stats.shortfall}", err=True)
    if not quiz.mcqs:
        typer.echo("No MCQ could be generated; nothing written.", err=True)
        raise typer.Exit(1)
    path = export(quiz, out, fmt)
    typer.echo(f"\nWrote {len(quiz.mcqs)} MCQs to {path} ({fmt.value})")

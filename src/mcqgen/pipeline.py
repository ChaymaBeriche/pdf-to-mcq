"""The whole pipeline, PDF to quiz, with every model loaded once.

extraction -> segmentation -> ranking (select ceil(oversample * N) candidate sentences) ->
answers -> question generation and filtering (second chances, duplicates) -> distractors ->
the N best-ranked MCQs, ordered by page (or ranking) -> ``Quiz``.

Over-generation makes up for the drops (no answer, question rejected by the filter, too few
distractors). The N MCQs kept are those ``ranking.select`` would
have chosen for N questions had every candidate survived: each section keeps up to its
quota for N, best MMR rank first, and seats a section cannot fill go to the best-ranked
remaining MCQs (``keep_best``).

``Pipeline`` loads each model on first use and keeps it for the next PDFs: the spaCy
pipeline (segmentation, distractors), MiniLM (ranking, duplicates, distractors), the
fine-tuned T5 (question generation) and the extractive QA model (filter). Any of them can
be passed in instead, which tests use to run without models.
"""

import math
import subprocess
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import mcqgen.offline  # noqa: F401  (sets the Hugging Face offline variables first)
from mcqgen.answers import extract_answers
from mcqgen.config import PAGE_ORDER, PipelineConfig
from mcqgen.distractors import Analyser, DistractorOutcome, SynsetLookup, WordCheck, build_mcqs
from mcqgen.extraction import extract_document
from mcqgen.filtering import (
    QAFunction,
    QAModel,
    SentenceOutcome,
    generate_and_filter,
    remove_duplicates,
    summarise,
)
from mcqgen.qg import PROJECT_ROOT, QGInput, QuestionGenerator
from mcqgen.ranking import Encoder, encode, rank_sentences, section_quotas, select
from mcqgen.schemas import (
    MCQ,
    SURPLUS,
    AnswerExtraction,
    Document,
    GeneratedQuestion,
    MCQExplanation,
    Quiz,
    QuizMetadata,
    QuizStats,
    RankedSentence,
    Sentence,
)
from mcqgen.segmentation import known_word_checker, load_nlp, segment_document

if TYPE_CHECKING:
    from spacy.language import Language

# Called with the stage about to run and the share of stages already done (0 to 1), and
# with ("done", 1.0) at the end.
ProgressCallback = Callable[[str, float], None]

STAGES = ("extraction", "segmentation", "ranking", "answers", "questions", "distractors")
DONE = "done"

NO_ANSWER = "no_answer"


class Generator(Protocol):
    def generate(self, items: Sequence[QGInput]) -> list[GeneratedQuestion]: ...


@dataclass
class PipelineRun:
    """Everything one run produced, stage by stage, for inspection.

    ``outcomes`` has one entry per selected sentence (``extraction.answers``), ``results``
    one per question the filter accepted, and ``kept`` the MCQs of the quiz: at most
    ``n_questions`` of the results with an MCQ, in the quiz's order.
    """

    pdf_path: Path
    n_questions: int
    page_range: tuple[int, int] | None
    document: Document
    sentences: list[Sentence]
    ranked: list[RankedSentence]
    selected: list[RankedSentence]
    extraction: AnswerExtraction
    outcomes: list[SentenceOutcome]
    results: list[DistractorOutcome]
    kept: list[DistractorOutcome]

    @property
    def mcqs(self) -> list[MCQ]:
        """The quiz's MCQs, in order."""
        return [r.mcq for r in self.kept if r.mcq is not None]

    @property
    def surplus(self) -> list[MCQ]:
        """MCQs built but not among the ``n_questions`` best-ranked."""
        kept = {id(r) for r in self.kept}
        return [r.mcq for r in self.results if r.mcq is not None and id(r) not in kept]


class Pipeline:
    """The pipeline with its models, each loaded on first use and then reused."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        nlp: "Language | None" = None,
        encoder: Encoder | None = None,
        generator: Generator | None = None,
        qa: QAFunction | None = None,
        analyse: Analyser | None = None,
        synsets: SynsetLookup | None = None,
        is_known: WordCheck | None = None,
        show_progress: bool = True,
    ) -> None:
        """``is_known`` replaces the known-word check of distractors for every document;
        by default it is built per document from the spaCy vocabulary and its word counts.
        ``show_progress`` lets question generation show a progress bar over its batches."""
        self.config = config or PipelineConfig()
        self._nlp = nlp
        self._encoder = encoder
        self._generator = generator
        self._qa = qa
        self._analyse = analyse
        self._synsets = synsets
        self._is_known = is_known
        self.show_progress = show_progress

    # --- Models, loaded on first use ---------------------------------------------------------

    @property
    def nlp(self) -> "Language":
        if self._nlp is None:
            self._nlp = load_nlp()
        return self._nlp

    @property
    def encoder(self) -> Encoder:
        # ranking.encode loads MiniLM on its first call and keeps it.
        return self._encoder or encode

    @property
    def generator(self) -> Generator:
        if self._generator is None:
            self._generator = QuestionGenerator(
                self.config.qg.resolved_model_path(), show_progress=self.show_progress
            )
        return self._generator

    @property
    def qa(self) -> QAFunction:
        if self._qa is None:
            qa = self.config.qa
            self._qa = QAModel(qa.model_name, qa.batch_size, qa.max_length, qa.max_answer_tokens)
        return self._qa

    def _word_check(self, document: Document) -> WordCheck:
        if self._is_known is not None:
            return self._is_known
        return known_word_checker(
            self.nlp.vocab, document.word_counts, self.config.segmentation.min_document_count
        )

    # --- Running -----------------------------------------------------------------------------

    def run(
        self,
        pdf_path: str | Path,
        n_questions: int,
        page_range: tuple[int, int] | None = None,
        progress: ProgressCallback | None = None,
    ) -> PipelineRun:
        """Run every stage on a PDF and keep every intermediate result.

        ``ceil(config.quiz.oversample * n_questions)`` sentences are selected; the
        ``n_questions`` best MCQs are kept. ``page_range`` is (first, last), 1-based and
        inclusive; None reads every page.
        """
        if n_questions < 1:
            raise ValueError(f"n_questions must be at least 1, got {n_questions}")
        pdf_path = Path(pdf_path)
        if not pdf_path.is_file():
            raise FileNotFoundError(f"no such PDF: {pdf_path}")
        config = self.config

        def stage(index: int) -> None:
            if progress is not None:
                progress(STAGES[index], index / len(STAGES))

        stage(0)
        document = extract_document(pdf_path, config.extraction, pages=page_range)
        stage(1)
        sentences = segment_document(document, config.segmentation, nlp=self.nlp)
        stage(2)
        ranked = rank_sentences(sentences, config.ranking, encoder=self.encoder)
        selected = select(ranked, math.ceil(config.quiz.oversample * n_questions))
        stage(3)
        extraction = extract_answers(sentences, selected, config.answers)
        stage(4)
        outcomes = generate_and_filter(
            extraction.answers, sentences, self.generator.generate, self.qa, config.filtering
        )
        remove_duplicates(outcomes, embed=self.encoder, config=config.filtering)
        stage(5)
        results = build_mcqs(
            [o.kept for o in outcomes if o.kept is not None],
            extraction.pool,
            embed=self.encoder,
            analyse=self._analyse,
            synsets=self._synsets,
            is_known=self._word_check(document),
            config=config.distractors,
            word_counts=document.word_counts,
        )
        ranks = {id(o.answers.ranked.sentence): o.answers.ranked for o in outcomes}
        kept = order_mcqs(keep_best(results, ranks, ranked, n_questions), ranks, config.quiz.order)
        for result in kept:
            if result.mcq is not None:
                result.mcq.explanation = explain(result, ranks)
        if progress is not None:
            progress(DONE, 1.0)
        return PipelineRun(
            pdf_path=pdf_path,
            n_questions=n_questions,
            page_range=page_range,
            document=document,
            sentences=sentences,
            ranked=ranked,
            selected=selected,
            extraction=extraction,
            outcomes=outcomes,
            results=results,
            kept=kept,
        )

    def generate_quiz(
        self,
        pdf_path: str | Path,
        n_questions: int,
        page_range: tuple[int, int] | None = None,
        progress: ProgressCallback | None = None,
    ) -> Quiz:
        """Up to ``n_questions`` MCQs from a PDF (or its pages ``page_range``, 1-based and
        inclusive), with the run's metadata and per-stage counts."""
        run = self.run(pdf_path, n_questions, page_range, progress)
        return Quiz(mcqs=run.mcqs, metadata=self.metadata(run), stats=run_stats(run))

    def metadata(self, run: PipelineRun) -> QuizMetadata:
        commit, dirty = git_state()
        return QuizMetadata(
            source=run.pdf_path.name,
            page_range=run.page_range,
            n_requested=run.n_questions,
            qg_model_path=self.config.qg.model_path,
            config=self.config.to_dict(),
            git_commit=commit,
            git_dirty=dirty,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            version=package_version(),
        )


# --- Choosing and ordering the MCQs --------------------------------------------------------

# Ranked sentence of each sentence, by ``id(sentence)``.
RankLookup = dict[int, RankedSentence]


def _rank(result: DistractorOutcome, ranks: RankLookup) -> RankedSentence:
    return ranks[id(result.result.question.sentence)]


def keep_best(
    results: Sequence[DistractorOutcome],
    ranks: RankLookup,
    ranked: Sequence[RankedSentence],
    n: int,
) -> list[DistractorOutcome]:
    """The ``n`` best-ranked results with an MCQ, in ranking order.

    Each section first keeps up to its quota for ``n`` questions (``ranking.section_quotas``)
    in MMR order; seats left by sections short of MCQs go to the remaining MCQs, best MMR
    rank then relevance first, whatever their section.
    """
    built = [r for r in results if r.mcq is not None]
    built.sort(key=lambda r: (_rank(r, ranks).mmr_rank, -_rank(r, ranks).relevance))
    quotas = section_quotas(ranked, n)
    taken: Counter[int] = Counter()
    chosen: list[DistractorOutcome] = []
    for r in built:
        section = _rank(r, ranks).sentence.section_index
        if taken[section] < quotas.get(section, 0):
            chosen.append(r)
            taken[section] += 1
    chosen_ids = {id(r) for r in chosen}
    chosen += [r for r in built if id(r) not in chosen_ids][: max(n - len(chosen), 0)]
    return chosen


def order_mcqs(
    results: Sequence[DistractorOutcome], ranks: RankLookup, order: str
) -> list[DistractorOutcome]:
    """The results by page then reading position (``order == "page"``), or in selection
    order: section, then MMR rank."""

    def key(r: DistractorOutcome) -> tuple[int, ...]:
        rank = _rank(r, ranks)
        sentence = rank.sentence
        if order == PAGE_ORDER:
            return sentence.page, sentence.section_index, sentence.position
        return sentence.section_index, rank.mmr_rank

    return sorted(results, key=key)


def explain(result: DistractorOutcome, ranks: RankLookup) -> MCQExplanation:
    """Why a result's sentence was chosen (ranking) and how its question passed (QA)."""
    rank = _rank(result, ranks)
    verdict = result.result
    return MCQExplanation(
        relevance=rank.relevance,
        tfidf=rank.tfidf,
        centrality=rank.centrality,
        mmr_rank=rank.mmr_rank,
        tfidf_norm=rank.tfidf_norm,
        centrality_norm=rank.centrality_norm,
        flags=tuple(rank.flags),
        qa_answer=verdict.qa_answer,
        qa_score=verdict.qa_score,
        f1=verdict.f1,
        attempt=verdict.attempt,
    )


# --- Statistics and provenance ---------------------------------------------------------------


def run_stats(run: PipelineRun) -> QuizStats:
    """What each stage of a run kept; see ``QuizStats``."""
    summary = summarise(run.outcomes)
    dropped: Counter[str] = Counter()
    for outcome in run.outcomes:
        if not outcome.attempts:
            dropped[NO_ANSWER] += 1
        elif outcome.kept is None:
            dropped[outcome.attempts[-1].reason or "rejected"] += 1
    for result in run.results:
        if result.mcq is None:
            dropped[result.reason or "no_mcq"] += 1
    if run.surplus:
        dropped[SURPLUS] += len(run.surplus)
    mcqs = len(run.mcqs)
    shortfall = None
    if mcqs < run.n_questions:
        shortfall = (
            f"requested {run.n_questions}, produced {mcqs}: document too small or too many drops"
        )
    return QuizStats(
        pages=run.document.stats.pages,
        requested=run.n_questions,
        sentences_total=len(run.sentences),
        sentences_kept=sum(s.keep for s in run.sentences),
        selected=len(run.selected),
        with_answers=sum(a.answer is not None for a in run.extraction.answers),
        questions_generated=sum(len(o.attempts) for o in run.outcomes),
        accepted_first=summary.accepted_first,
        recovered=summary.recovered,
        duplicates=summary.duplicates,
        accepted=summary.final,
        mcqs=mcqs,
        rejected_first={r: n for r, n in summary.rejected_first.items() if n},
        dropped=dict(dropped.most_common()),
        shortfall=shortfall,
    )


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def git_state() -> tuple[str | None, bool | None]:
    """The checked-out commit and whether tracked files have uncommitted changes; (None,
    None) outside a git checkout or without git."""
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return None, None
    status = _git("status", "--porcelain", "--untracked-files=no")
    return commit, (bool(status) if status is not None else None)


def package_version() -> str:
    try:
        return version("mcqgen")
    except PackageNotFoundError:
        return "unknown"

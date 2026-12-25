"""End-to-end test of the pipeline without models.

Extraction, segmentation, ranking and answer extraction (which need a PDF and spaCy parses)
are replaced by fakes returning a small hand-built document; selection, question generation
(``QuestionGenerator`` with a fake model), filtering with second chances and duplicates,
distractors and the quiz statistics run for real, with a fake QA model, embedder and parse.
"""

import os
import re
import subprocess
import sys
import zlib
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import mcqgen.pipeline as pipeline_module
from mcqgen.config import PipelineConfig, QuizConfig
from mcqgen.distractors import DistractorConfig, TextInfo
from mcqgen.filtering import QAPrediction
from mcqgen.pipeline import DONE, STAGES, Pipeline, keep_best
from mcqgen.qg import GenerationSettings, QuestionGenerator
from mcqgen.qg_format import HL_TOKEN
from mcqgen.schemas import (
    AnswerExtraction,
    AnswerSpan,
    Block,
    Document,
    ExtractionStats,
    RankedSentence,
    Section,
    Sentence,
    SentenceAnswers,
)

# Sentence text -> (answer, alternatives, type); None: no answer. Ranked in this order.
SENTENCES: dict[str, tuple[str, list[str], str] | None] = {
    "Plants capture light with chlorophyll in their leaves.": ("chlorophyll", [], "CONCEPT"),
    "Cells get their energy from mitochondria during respiration.": (
        "mitochondria",
        [],
        "CONCEPT",
    ),
    "Proteins are assembled by the ribosome from amino acids.": ("ribosome", [], "CONCEPT"),
    "This is shown in the next figure of the chapter.": None,
    "Evolution by natural selection was proposed by Darwin in 1859.": ("Darwin", [], "PERSON"),
    "Genetic material sits in the nucleus behind a membrane.": (
        "nucleus",
        ["membrane"],
        "CONCEPT",
    ),
    "Reactions in the cell are sped up by an enzyme at body heat.": ("enzyme", [], "CONCEPT"),
}
# Answer -> generated question (the same question twice makes a duplicate; no question word
# makes a bad form).
QUESTIONS = {
    "chlorophyll": "What do plants capture light with?",
    "mitochondria": "Where do cells get their energy from?",
    "ribosome": "What assembles proteins from amino acids?",
    "Darwin": "Who proposed evolution by natural selection?",
    "nucleus": "Genetic material sits here.",
    "membrane": "What separates the genetic material from the rest?",
    "enzyme": "What do plants capture light with?",
}
POOL = {
    "CONCEPT": [
        "chlorophyll",
        "mitochondria",
        "ribosome",
        "nucleus",
        "membrane",
        "enzyme",
        "glucose",
        "cytoplasm",
    ],
    "PERSON": ["Darwin", "Mendel"],
}
WRONG_QA = {"What assembles proteins from amino acids?": "amino acids"}
CONFIG = PipelineConfig(distractors=DistractorConfig(min_similarity=-1.0, max_similarity=1.0))
SETTINGS = GenerationSettings(64, 32, 1, 0, 4)


def build_sentences() -> list[Sentence]:
    sentences = [Sentence("Chapter 1", 0, 2, 0, 0, keep=False, drop_reason="too_short")]
    for i, text in enumerate(SENTENCES, 1):
        sentences.append(Sentence(text, 0, 2 + i % 2, i, i, keep=True))
    return sentences


class FakeStages:
    """The stages that need a PDF or spaCy, recording what they were given."""

    def __init__(self) -> None:
        self.sentences = build_sentences()
        self.calls: list[tuple] = []

    def extract(self, path: Path, config, pages=None) -> Document:
        self.calls.append(("extract", Path(path).name, pages))
        blocks = [Block(s.text, s.page, 0) for s in self.sentences]
        stats = ExtractionStats(pages=2, blocks_read=len(blocks), blocks_kept=len(blocks))
        return Document(str(path), [Section("Biology", 2, 3, blocks)], stats, {"cell": 3})

    def segment(self, document: Document, config, nlp=None) -> list[Sentence]:
        self.calls.append(("segment", nlp))
        return self.sentences

    def rank(self, sentences: Sequence[Sentence], config, encoder=None) -> list[RankedSentence]:
        kept = [s for s in sentences if s.keep]
        return [
            RankedSentence(s, 0.5, 0.5, 0.5, 0.5, 1.0 - rank / 10, 0.5, rank)
            for rank, s in enumerate(kept, 1)
        ]

    def answers(self, sentences, selected: Sequence[RankedSentence], config) -> AnswerExtraction:
        items = []
        for ranked in selected:
            found = SENTENCES[ranked.sentence.text]
            if found is None:
                items.append(SentenceAnswers(ranked, None))
                continue
            answer, alternatives, answer_type = found
            spans = [span(ranked.sentence, text, answer_type) for text in [answer, *alternatives]]
            items.append(SentenceAnswers(ranked, spans[0], spans[1:]))
        return AnswerExtraction(items, POOL)


def span(sentence: Sentence, text: str, answer_type: str) -> AnswerSpan:
    start = sentence.text.index(text)
    return AnswerSpan(text, start, start + len(text), answer_type, "ner", 1.0)


def fake_model(texts: list[str]) -> list[str]:
    """The fine-tuned T5's stand-in: the question for the highlighted answer."""
    hl = re.escape(HL_TOKEN)
    return [QUESTIONS[re.search(rf"{hl} (.+?) {hl}", text)[1]] for text in texts]


def fake_qa(pairs: Sequence[tuple[str, str]]) -> list[QAPrediction]:
    """Answers each question with the answer it was generated for (found in the window),
    except the questions of WRONG_QA."""
    predictions = []
    for question, window in pairs:
        answer = WRONG_QA.get(question) or next(
            a for a, q in QUESTIONS.items() if q == question and a in window
        )
        predictions.append(QAPrediction(answer, 0.9))
    return predictions


def fake_encoder(texts: list[str]) -> np.ndarray:
    """A fixed pseudo-random unit vector per text: only equal texts are near-identical."""
    rows = [np.random.default_rng(zlib.crc32(t.encode())).normal(size=32) for t in texts]
    vectors = np.array(rows) if rows else np.zeros((0, 32))
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def fake_analysis(texts: list[str]) -> list[TextInfo]:
    infos = []
    for text in texts:
        words = re.findall(r"[A-Za-z]+", text)
        lemmas = [w.lower() for w in words]
        infos.append(TextInfo(frozenset(lemmas), tuple(words), lemmas[-1], tuple(words)))
    return infos


@pytest.fixture
def stages(monkeypatch: pytest.MonkeyPatch) -> FakeStages:
    fake = FakeStages()
    monkeypatch.setattr(pipeline_module, "extract_document", fake.extract)
    monkeypatch.setattr(pipeline_module, "segment_document", fake.segment)
    monkeypatch.setattr(pipeline_module, "rank_sentences", fake.rank)
    monkeypatch.setattr(pipeline_module, "extract_answers", fake.answers)
    return fake


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    path = tmp_path / "biology.pdf"
    path.write_bytes(b"%PDF-1.7 (never read: extraction is faked)")
    return path


def make_pipeline() -> Pipeline:
    return Pipeline(
        CONFIG,
        nlp="fake nlp",  # type: ignore[arg-type]
        encoder=fake_encoder,
        generator=QuestionGenerator(settings=SETTINGS, batch_generator=fake_model),
        qa=fake_qa,
        analyse=fake_analysis,
        synsets=lambda text: set(),
        is_known=lambda word: True,
    )


def test_generate_quiz_end_to_end(stages: FakeStages, pdf: Path) -> None:
    progress: list[tuple[str, float]] = []

    quiz = make_pipeline().generate_quiz(
        pdf, 7, page_range=(2, 3), progress=lambda s, f: progress.append((s, f))
    )

    assert stages.calls == [("extract", "biology.pdf", (2, 3)), ("segment", "fake nlp")]
    assert progress == [(s, i / len(STAGES)) for i, s in enumerate(STAGES)] + [(DONE, 1.0)]

    # Sorted by page (sentence 1 is on page 3, sentences 2 and 6 on page 2), then position.
    assert [m.question for m in quiz.mcqs] == [
        "Where do cells get their energy from?",
        "What separates the genetic material from the rest?",
        "What do plants capture light with?",
    ]
    for mcq in quiz.mcqs:
        assert len(mcq.options) == 4
        assert mcq.options[mcq.correct_index] == mcq.answer.text
        assert {d.text for d in mcq.distractors} <= set(POOL["CONCEPT"]) - {mcq.answer.text}
    assert quiz.mcqs[1].answer.text == "membrane"  # second chance
    assert [m.page for m in quiz.mcqs] == [2, 2, 3]
    for mcq in quiz.mcqs:
        e = mcq.explanation
        assert e is not None
        assert e.mmr_rank >= 1 and e.f1 is not None and e.qa_score is not None
    assert [m.explanation.attempt for m in quiz.mcqs] == [1, 2, 1]

    s = quiz.stats
    # 7 requested, ceil(2.0 * 7) = 14 candidates wanted, but the document has only 7.
    assert (s.pages, s.requested, s.sentences_total, s.sentences_kept) == (2, 7, 8, 7)
    assert (s.selected, s.with_answers, s.questions_generated) == (7, 6, 7)
    assert (s.accepted_first, s.recovered, s.duplicates, s.accepted, s.mcqs) == (4, 1, 1, 4, 3)
    assert s.rejected_first == {"bad_form": 1, "not_answerable": 1}
    assert s.dropped == {
        "no_answer": 1,
        "not_answerable": 1,
        "duplicate": 1,
        "insufficient_distractors": 1,
    }
    assert s.selected == s.mcqs + sum(s.dropped.values())
    assert s.shortfall == "requested 7, produced 3: document too small or too many drops"

    m = quiz.metadata
    assert (m.source, m.page_range, m.n_requested) == ("biology.pdf", (2, 3), 7)
    assert m.qg_model_path == "outputs/t5-base-window/final"
    assert m.config == CONFIG.to_dict()
    assert m.config["distractors"]["min_similarity"] == -1.0
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\+00:00", m.created_at)
    assert m.git_commit is None or re.fullmatch(r"[0-9a-f]{40}", m.git_commit)


def test_oversampling_makes_up_for_drops(stages: FakeStages, pdf: Path) -> None:
    # 2 requested -> 4 candidates: sentences 1 and 2 give MCQs, 3 is not answerable, 4 has
    # no answer. Without over-generation the same 2 would be the only candidates.
    quiz = make_pipeline().generate_quiz(pdf, 2)

    s = quiz.stats
    assert (s.requested, s.selected, s.mcqs, s.shortfall) == (2, 4, 2, None)
    assert s.dropped == {"not_answerable": 1, "no_answer": 1}
    assert quiz.metadata.page_range is None
    assert stages.calls[0] == ("extract", "biology.pdf", None)


def test_surplus_mcqs_are_dropped_best_ranked_kept(stages: FakeStages, pdf: Path) -> None:
    # 3 requested -> 6 candidates; sentences 1, 2 and 6 give MCQs and 5 lacks distractors.
    # Sentence 3 is unanswerable, so the 3rd MCQ comes from sentence 6, beyond the first 3.
    quiz = make_pipeline().generate_quiz(pdf, 3)
    assert [m.answer.text for m in quiz.mcqs] == ["mitochondria", "membrane", "chlorophyll"]
    assert quiz.stats.shortfall is None

    # 1 requested -> 2 candidates, both give MCQs: the best-ranked (sentence 1) is kept.
    quiz = make_pipeline().generate_quiz(pdf, 1)
    s = quiz.stats
    assert [m.answer.text for m in quiz.mcqs] == ["chlorophyll"]
    assert (s.selected, s.mcqs, s.dropped) == (2, 1, {"surplus": 1})
    assert s.selected == s.mcqs + sum(s.dropped.values())


def test_ranking_order_keeps_the_selection_order(stages: FakeStages, pdf: Path) -> None:
    config = replace(CONFIG, quiz=QuizConfig(order="ranking"))
    pipeline = make_pipeline()
    pipeline.config = config

    quiz = pipeline.generate_quiz(pdf, 7)

    assert [m.answer.text for m in quiz.mcqs] == ["chlorophyll", "mitochondria", "membrane"]
    assert quiz.metadata.config["quiz"]["order"] == "ranking"


def test_oversample_one_builds_exactly_n_candidates(stages: FakeStages, pdf: Path) -> None:
    pipeline = make_pipeline()
    pipeline.config = replace(CONFIG, quiz=QuizConfig(oversample=1.0))

    quiz = pipeline.generate_quiz(pdf, 3)

    assert quiz.stats.selected == 3
    assert quiz.stats.mcqs == 2
    assert quiz.stats.shortfall == "requested 3, produced 2: document too small or too many drops"


def built(section: int, rank: int) -> SimpleNamespace:
    """A DistractorOutcome stand-in with an MCQ, for a sentence of ``section`` at ``rank``."""
    sentence = Sentence(f"S{section} r{rank}", section, 1, 0, rank, keep=True)
    return SimpleNamespace(
        mcq=object(), result=SimpleNamespace(question=SimpleNamespace(sentence=sentence))
    )


def ranked_for(items: list[SimpleNamespace], sizes: dict[int, int]) -> tuple[dict, list]:
    """The rank lookup of ``items`` and a ranking with ``sizes[s]`` sentences per section."""
    ranks = {}
    for item in items:
        sentence = item.result.question.sentence
        ranks[id(sentence)] = RankedSentence(sentence, 0, 0, 0, 0, 1.0, 0, sentence.position)
    ranking = [
        RankedSentence(Sentence("x", s, 1, 0, r, keep=True), 0, 0, 0, 0, 1.0, 0, r)
        for s, size in sizes.items()
        for r in range(1, size + 1)
    ]
    return ranks, ranking


def test_keep_best_follows_the_section_quotas() -> None:
    # Quotas for 4 questions over sections of 6 and 2 sentences: 3 and 1.
    items = [built(0, 1), built(0, 2), built(0, 4), built(0, 5), built(1, 2)]
    ranks, ranking = ranked_for(items, {0: 6, 1: 2})

    chosen = keep_best(items, ranks, ranking, 4)

    labels = [r.result.question.sentence.text for r in chosen]
    assert labels == ["S0 r1", "S0 r2", "S1 r2", "S0 r4"]


def test_keep_best_gives_unfilled_seats_to_the_best_remaining() -> None:
    # Section 1 has no MCQ left: its seat goes to section 0's next best.
    items = [built(0, 1), built(0, 2), built(0, 4), built(0, 5)]
    ranks, ranking = ranked_for(items, {0: 6, 1: 2})

    chosen = keep_best(items, ranks, ranking, 4)

    assert [r.result.question.sentence.text for r in chosen] == ["S0 r1", "S0 r2", "S0 r4", "S0 r5"]
    assert keep_best(items[:2], ranks, ranking, 4) == items[:2]


def test_models_load_lazily_and_once(
    stages: FakeStages, pdf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loads: list[str] = []

    def load_nlp() -> SimpleNamespace:
        loads.append("nlp")
        return SimpleNamespace(vocab=None)

    def generator(model_path: Path, show_progress: bool) -> QuestionGenerator:
        path = model_path.relative_to(model_path.parents[2]).as_posix()
        loads.append(f"qg {path} progress={show_progress}")
        return QuestionGenerator(settings=SETTINGS, batch_generator=fake_model)

    def qa(model_name: str, *args) -> object:
        loads.append(f"qa {model_name}")
        return fake_qa

    monkeypatch.setattr(pipeline_module, "load_nlp", load_nlp)
    monkeypatch.setattr(pipeline_module, "QuestionGenerator", generator)
    monkeypatch.setattr(pipeline_module, "QAModel", qa)
    monkeypatch.setattr(pipeline_module, "known_word_checker", lambda *a: lambda w: True)
    pipeline = Pipeline(
        CONFIG,
        encoder=fake_encoder,
        analyse=fake_analysis,
        synsets=lambda t: set(),
        show_progress=False,
    )
    assert loads == []

    first = pipeline.generate_quiz(pdf, 7)
    second = pipeline.generate_quiz(pdf, 7)

    assert loads == [
        "nlp",
        "qg outputs/t5-base-window/final progress=False",
        "qa deepset/roberta-base-squad2",
    ]
    assert [m.question for m in first.mcqs] == [m.question for m in second.mcqs]


def test_missing_pdf_or_bad_n(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no such PDF"):
        make_pipeline().run(tmp_path / "absent.pdf", 5)
    with pytest.raises(ValueError, match="at least 1"):
        make_pipeline().run(tmp_path / "absent.pdf", 0)


def test_offline_variables_are_set_before_any_model_library() -> None:
    code = (
        "import os, sys; import mcqgen.pipeline; "
        "print([os.environ.get(v) for v in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', "
        "'HF_DATASETS_OFFLINE')]); "
        "print([m for m in ('transformers', 'sentence_transformers', 'huggingface_hub') "
        "if m in sys.modules])"
    )
    env = {k: v for k, v in os.environ.items() if not k.endswith("_OFFLINE")}
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True
    )

    assert done.stdout.split("\n")[:2] == ["['1', '1', '1']", "[]"]

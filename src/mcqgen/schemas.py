"""Data structures shared between pipeline stages."""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from spacy.tokens import Span


@dataclass
class Block:
    """A cleaned layout block: a slide title, a bullet, a paragraph...

    Attributes:
        text: the block's lines joined with spaces, after character and layout cleaning.
        page: 1-based page number.
        section_index: index of the block's section in ``Document.sections``.
        font_size: dominant font size of the block, in points.
    """

    text: str
    page: int
    section_index: int
    font_size: float = 0.0


@dataclass
class Section:
    """A chapter, or the whole document when it has no chapter headings."""

    title: str
    first_page: int
    last_page: int
    blocks: list[Block] = field(default_factory=list)


@dataclass
class ExtractionStats:
    """What extraction kept and dropped.

    ``blocks_read`` counts blocks after layout splitting and merging, so
    ``blocks_read == blocks_kept + sum(dropped.values())``.
    """

    pages: int = 0
    blocks_read: int = 0
    blocks_kept: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    scanned_pages: list[int] = field(default_factory=list)
    references_page: int | None = None


@dataclass
class Document:
    """A PDF after extraction.

    ``word_counts`` maps each lowercased word to how often the PDF uses it unbroken (see
    ``extraction.document_word_counts``); its keys are ``extraction.document_vocabulary``.
    """

    source_path: str
    sections: list[Section]
    stats: ExtractionStats
    word_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class Sentence:
    """A sentence of a block, kept or dropped by segmentation.

    Attributes:
        text: the sentence text.
        section_index: index of the sentence's section in ``Document.sections``.
        page: 1-based page number of the sentence's block.
        block_index: index of the sentence's block in its section's ``blocks``.
        position: index of the sentence among all sentences (kept and dropped) of its
            section, in reading order; neighbours share a section and differ by one.
        keep: whether a question can be built from the sentence.
        drop_reason: the first filter the sentence failed, or None when kept.
        span: the spaCy span of the sentence, with tags, parse and entities, so later stages
            reuse the parse; None when the sentence was not built by spaCy.
    """

    text: str
    section_index: int
    page: int
    block_index: int
    position: int
    keep: bool
    drop_reason: str | None = None
    span: "Span | None" = field(default=None, repr=False, compare=False)


@dataclass
class RankedSentence:
    """A kept sentence with the scores that ranked it, to explain why it was chosen.

    Attributes:
        sentence: the sentence.
        tfidf: mean TF-IDF weight of its content words, IDF over the whole document.
        centrality: cosine similarity of its embedding to the centroid of its section's kept
            sentences.
        tfidf_norm: ``tfidf`` min-max normalised among its section's kept sentences.
        centrality_norm: ``centrality`` min-max normalised the same way.
        relevance: ``w * tfidf_norm + (1 - w) * centrality_norm``, set to 0 for
            meta-discourse and multiplied by the pronoun penalty for a pronoun subject.
        mmr_score: ``lambda * relevance - (1 - lambda) * redundancy`` when it was picked,
            redundancy being its highest cosine similarity to the sentences picked before.
        mmr_rank: 1-based order in which MMR picked it within its section; meta-discourse
            sentences are left out of MMR and ranked after all the others.
        flags: why the ranking demoted it, for the app to show: "meta_discourse" (talks
            about the document, never selected) and/or "pronoun_subject" (penalised).
    """

    sentence: Sentence
    tfidf: float
    centrality: float
    tfidf_norm: float
    centrality_norm: float
    relevance: float
    mmr_score: float
    mmr_rank: int
    flags: tuple[str, ...] = ()


@dataclass
class AnswerSpan:
    """A span of a sentence chosen, or kept as an alternative, as a question's answer.

    Attributes:
        text: the answer text, exactly ``sentence.text[start:end]``.
        start: character offset of its first character within the sentence text.
        end: character offset just past its last character.
        answer_type: the spaCy entity label ("PERSON", "DATE"...) or "CONCEPT" for a noun
            chunk.
        source: "ner" for a named entity, "noun_chunk" for a noun chunk.
        score: how good an answer it is; higher is better (see ``answers.score_candidates``).
        reasons: what made the score, in the order applied, e.g. ("definition_subject",) or
            ("concept_tfidf=0.61", "few_distractors").
    """

    text: str
    start: int
    end: int
    answer_type: str
    source: str
    score: float
    reasons: tuple[str, ...] = ()


@dataclass
class SentenceAnswers:
    """The answer chosen for a selected sentence, and up to two alternatives.

    ``answer`` is None when no candidate passed the filters; ``alternatives`` are the next
    best candidates, best first.
    """

    ranked: RankedSentence
    answer: AnswerSpan | None
    alternatives: list[AnswerSpan] = field(default_factory=list)


@dataclass
class AnswerExtraction:
    """Answers for the selected sentences, and the document's answer pool.

    ``pool`` maps each answer type to every distinct candidate text of every kept sentence
    (deduplicated case-insensitively, first spelling kept, in reading order): distractors
    for an answer are drawn from the entries of its type.
    """

    answers: list[SentenceAnswers]
    pool: dict[str, list[str]]


@dataclass
class GeneratedQuestion:
    """A question generated for a selected sentence and its answer.

    Attributes:
        question: the generated question, whitespace normalised and ending with "?".
        answer: the answer it asks for, with offsets inside ``sentence.text``.
        window: the text the model saw: previous sentence + sentence + next sentence.
        window_answer_start: offset of the answer inside ``window``.
        sentence: the selected sentence the question is about.
    """

    question: str
    answer: AnswerSpan
    window: str
    window_answer_start: int
    sentence: Sentence


@dataclass
class FilterResult:
    """The quality filter's verdict on one generated question.

    Attributes:
        question: the question checked.
        accepted: whether it passed every check (and was not a duplicate).
        reason: the first check it failed ("bad_form", "too_short", "answer_leak",
            "not_answerable") or "duplicate"; None when accepted.
        qa_answer: the QA model's answer from the window; None when the model predicted no
            answer or the question never reached the QA check.
        qa_score: the QA model's probability for its prediction (the span, or no answer);
            None when the question never reached the QA check.
        f1: SQuAD token F1 between ``qa_answer`` and the question's answer; None when the
            question never reached the QA check.
        attempt: 1 for the sentence's chosen answer, 2 and 3 for its first and second
            alternative answers (second chances).
    """

    question: GeneratedQuestion
    accepted: bool
    reason: str | None = None
    qa_answer: str | None = None
    qa_score: float | None = None
    f1: float | None = None
    attempt: int = 1


@dataclass
class Distractor:
    """A wrong option.

    Attributes:
        text: the option text.
        similarity: cosine similarity of its MiniLM embedding to the answer's.
        source: "pool" for another candidate answer of the document, "generated" for a
            nearby numeric value.
    """

    text: str
    similarity: float
    source: str


@dataclass
class MCQExplanation:
    """Why an MCQ's sentence was chosen and how its question passed the filter.

    Ranking scores are those of the source sentence's ``RankedSentence``; QA fields are
    those of the accepted ``FilterResult``.

    Attributes:
        relevance: the sentence's relevance (TF-IDF and centrality, with penalties).
        tfidf: mean TF-IDF weight of its content words.
        centrality: cosine similarity to its section's centroid.
        mmr_rank: 1-based order in which MMR picked it within its section.
        tfidf_norm: ``tfidf`` min-max normalised within its section (0 to 1).
        centrality_norm: ``centrality`` min-max normalised within its section (0 to 1).
        flags: ranking flags ("meta_discourse", "pronoun_subject").
        qa_answer: the QA model's answer to the question; None for no answer.
        qa_score: the QA model's probability for that answer.
        f1: SQuAD token F1 between ``qa_answer`` and the MCQ's answer.
        attempt: 1 for the sentence's first answer, 2 and 3 for second chances.
    """

    relevance: float
    tfidf: float
    centrality: float
    mmr_rank: int
    tfidf_norm: float = 0.0
    centrality_norm: float = 0.0
    flags: tuple[str, ...] = ()
    qa_answer: str | None = None
    qa_score: float | None = None
    f1: float | None = None
    attempt: int = 1


@dataclass
class MCQ:
    """A finished multiple-choice question.

    Attributes:
        question: the question text.
        answer: the correct answer, with offsets inside ``sentence``.
        distractors: the wrong options, in the order chosen (best first).
        options: the answer and the distractors, shuffled with a seed fixed per question.
        correct_index: index of the answer in ``options``.
        sentence: the source sentence.
        page: 1-based page of the source sentence.
        section_index: index of its section in ``Document.sections``.
        explanation: why it was chosen, set by the pipeline for the quiz's MCQs.
        edited: whether a person changed its question or options after generation.
    """

    question: str
    answer: AnswerSpan
    distractors: list[Distractor]
    options: list[str]
    correct_index: int
    sentence: str
    page: int
    section_index: int
    explanation: MCQExplanation | None = None
    edited: bool = False


# ``QuizStats.dropped`` reason for an MCQ built but not among the requested best-ranked.
SURPLUS = "surplus"


@dataclass
class QuizStats:
    """What each stage kept, for one quiz.

    Attributes:
        pages: pages read.
        requested: MCQs asked for (``n``).
        sentences_total: sentences found by segmentation, kept and dropped.
        sentences_kept: sentences a question can be built from.
        selected: candidate sentences chosen by ranking: ``ceil(oversample * requested)``,
            or fewer when the document has fewer selectable sentences.
        with_answers: selected sentences with an answer.
        questions_generated: questions generated, second chances included.
        accepted_first: sentences whose first question passed the filter.
        recovered: sentences whose first question failed but a second chance passed.
        duplicates: passed questions rejected as duplicates of better-ranked ones.
        accepted: questions accepted by the filter, duplicates removed.
        mcqs: finished MCQs kept, at most ``requested``.
        rejected_first: first-attempt filter rejections, by reason.
        dropped: selected sentences that gave no kept MCQ, by reason: "no_answer", the
            filter's reason for the last question tried, "insufficient_distractors", or
            "surplus" for an MCQ built but not among the ``requested`` best-ranked;
            ``selected == mcqs + sum(dropped.values())``.
        shortfall: None when ``mcqs == requested``, else why fewer were produced.
    """

    pages: int = 0
    requested: int = 0
    sentences_total: int = 0
    sentences_kept: int = 0
    selected: int = 0
    with_answers: int = 0
    questions_generated: int = 0
    accepted_first: int = 0
    recovered: int = 0
    duplicates: int = 0
    accepted: int = 0
    mcqs: int = 0
    rejected_first: dict[str, int] = field(default_factory=dict)
    dropped: dict[str, int] = field(default_factory=dict)
    shortfall: str | None = None


@dataclass
class QuizMetadata:
    """Where a quiz comes from and how it was made, to reproduce it.

    Attributes:
        source: file name of the PDF.
        page_range: (first, last) pages read, 1-based and inclusive; None for all pages.
        n_requested: questions asked for.
        qg_model_path: the question generation model folder, as configured.
        config: the full ``PipelineConfig`` used, as a dict.
        git_commit: commit of the code that made it; None outside a git checkout.
        git_dirty: whether tracked files had uncommitted changes; None outside a checkout.
        created_at: ISO 8601 UTC timestamp.
        version: version of the mcqgen package.
    """

    source: str
    page_range: tuple[int, int] | None
    n_requested: int
    qg_model_path: str
    config: dict[str, Any]
    git_commit: str | None
    git_dirty: bool | None
    created_at: str
    version: str


@dataclass
class Quiz:
    """The MCQs generated from one PDF, with how they were made and per-stage counts."""

    mcqs: list[MCQ]
    metadata: QuizMetadata
    stats: QuizStats

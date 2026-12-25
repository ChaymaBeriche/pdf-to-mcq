"""Tests for question generation that need no model: windows, inputs and batching."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from mcqgen.qg import (
    GenerationSettings,
    QuestionGenerator,
    build_input,
    build_window,
    in_batches,
    normalise_question,
)
from mcqgen.qg_format import highlight_answer
from mcqgen.schemas import AnswerSpan, Sentence

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = GenerationSettings(
    max_source_length=512,
    max_target_length=64,
    num_beams=4,
    no_repeat_ngram_size=3,
    per_device_batch_size=3,
)


def section(index: int, *texts: str | tuple[str, str]) -> list[Sentence]:
    """Sentences of one section in reading order; a (text, reason) pair is a dropped one."""
    sentences = []
    for position, item in enumerate(texts):
        text, reason = item if isinstance(item, tuple) else (item, None)
        sentences.append(
            Sentence(
                text=text,
                section_index=index,
                page=1,
                block_index=position,
                position=position,
                keep=reason is None,
                drop_reason=reason,
            )
        )
    return sentences


def answer_in(sentence: Sentence, text: str) -> AnswerSpan:
    start = sentence.text.index(text)
    return AnswerSpan(text, start, start + len(text), "CONCEPT", "noun_chunk", 1.0)


DOCUMENT = [
    *section(0, "Enzymes are proteins.", "Each enzyme binds one substrate."),
    *section(
        1,
        "Photosynthesis happens in leaves.",
        ("x = 3 y + 4 z", "not_real_words"),
        "Chlorophyll absorbs red light.",
        ("Contact: lab@example.org", "contact_info"),
        ("Light", "too_short"),
        "Plants store sugar as starch.",
    ),
]


def find(text: str) -> Sentence:
    return next(s for s in DOCUMENT if s.text == text)


# --- Windows ---------------------------------------------------------------------------------


def test_window_is_previous_sentence_and_next() -> None:
    sentence = find("Each enzyme binds one substrate.")
    window, offset = build_window(sentence, DOCUMENT)
    assert window == "Enzymes are proteins. Each enzyme binds one substrate."
    assert window[offset:] == sentence.text


def test_neighbours_come_from_the_same_section_only() -> None:
    # The first sentence of section 1 follows section 0's last sentence in reading order.
    window, offset = build_window(find("Photosynthesis happens in leaves."), DOCUMENT)
    assert offset == 0
    assert "substrate" not in window
    window, _ = build_window(find("Each enzyme binds one substrate."), DOCUMENT)
    assert "Photosynthesis" not in window


def test_garbage_neighbours_are_skipped() -> None:
    sentence = find("Chlorophyll absorbs red light.")
    window, offset = build_window(sentence, DOCUMENT)
    # The formula line before and the e-mail line after are skipped for the next sentences.
    assert window == "Photosynthesis happens in leaves. Chlorophyll absorbs red light. Light"
    assert window[offset : offset + len(sentence.text)] == sentence.text


def test_other_dropped_neighbours_are_kept_as_context() -> None:
    window, _ = build_window(find("Plants store sugar as starch."), DOCUMENT)
    assert window == "Light Plants store sugar as starch."


def test_neighbours_follow_positions_not_list_order() -> None:
    shuffled = list(reversed(DOCUMENT))
    assert build_window(find("Each enzyme binds one substrate."), shuffled) == build_window(
        find("Each enzyme binds one substrate."), DOCUMENT
    )


def test_sentence_outside_the_document_is_an_error() -> None:
    [stranger] = section(0, "Enzymes are proteins.")  # equal text, but another object
    with pytest.raises(ValueError):
        build_window(stranger, DOCUMENT)


# --- Inputs ----------------------------------------------------------------------------------


def test_answer_offset_points_into_the_window() -> None:
    sentence = find("Chlorophyll absorbs red light.")
    item = build_input(sentence, answer_in(sentence, "red light"), DOCUMENT)
    assert item.window[item.answer_start : item.answer_start + len("red light")] == "red light"
    assert item.answer_start == len("Photosynthesis happens in leaves. ") + sentence.text.index(
        "red light"
    )


def test_input_is_exactly_highlight_answers_output() -> None:
    sentence = find("Chlorophyll absorbs red light.")
    item = build_input(sentence, answer_in(sentence, "Chlorophyll"), DOCUMENT)
    assert item.text == highlight_answer(item.window, "Chlorophyll", item.answer_start)
    assert item.text == (
        "generate question: Photosynthesis happens in leaves. <hl> Chlorophyll <hl> "
        "absorbs red light. Light"
    )


# --- Generation ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("What absorbs  red\nlight?", "What absorbs red light?"),
        ("What absorbs red light", "What absorbs red light?"),
        ("What absorbs red light .", "What absorbs red light?"),
        (" What absorbs red light ??", "What absorbs red light?"),
    ],
)
def test_question_is_normalised(raw: str, expected: str) -> None:
    assert normalise_question(raw) == expected


def test_generate_runs_in_batches_and_keeps_order() -> None:
    batches: list[list[str]] = []

    def fake(texts: list[str]) -> list[str]:
        batches.append(texts)
        return [f"  question  {len(batches)}.{i}" for i in range(len(texts))]

    generator = QuestionGenerator(settings=SETTINGS, batch_generator=fake)
    sentences = [s for s in DOCUMENT if s.keep]
    items = [build_input(s, answer_in(s, s.text.split()[0]), DOCUMENT) for s in sentences]
    items += items[:2]  # 7 items, batches of 3

    questions = generator.generate(items)

    assert [len(batch) for batch in batches] == [3, 3, 1]
    assert [text for batch in batches for text in batch] == [item.text for item in items]
    assert [q.question for q in questions] == [
        "question 1.0?", "question 1.1?", "question 1.2?",
        "question 2.0?", "question 2.1?", "question 2.2?",
        "question 3.0?",
    ]  # fmt: skip
    for item, question in zip(items, questions, strict=True):
        assert question.answer is item.answer
        assert question.sentence is item.sentence
        assert question.window == item.window
        assert question.window_answer_start == item.answer_start


def test_generate_with_no_items() -> None:
    generator = QuestionGenerator(settings=SETTINGS, batch_generator=lambda texts: texts)
    assert generator.generate([]) == []


@pytest.mark.parametrize("show", [True, False])
def test_progress_bar_can_be_hidden(show: bool, capsys: pytest.CaptureFixture[str]) -> None:
    assert in_batches(["a", "b", "c"], 2, lambda texts: texts, show_progress=show) == [
        "a",
        "b",
        "c",
    ]

    assert ("Generating" in capsys.readouterr().err) is show


def test_a_batch_with_the_wrong_number_of_outputs_is_an_error() -> None:
    with pytest.raises(ValueError):
        in_batches(["a", "b", "c"], 2, lambda texts: texts[:1])


def test_settings_are_read_from_the_training_config() -> None:
    settings = GenerationSettings.from_toml(ROOT / "configs" / "t5_base_window.toml")
    assert settings == GenerationSettings(
        max_source_length=512,
        max_target_length=64,
        num_beams=4,
        no_repeat_ngram_size=3,
        per_device_batch_size=16,
    )


# --- Package boundaries ----------------------------------------------------------------------


def test_package_never_imports_training() -> None:
    pattern = re.compile(r"^\s*(?:from|import)\s+training\b", re.MULTILINE)
    offenders = [
        path.name
        for path in (ROOT / "src" / "mcqgen").rglob("*.py")
        if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_training_uses_the_package_generation() -> None:
    import mcqgen.qg
    from training import evaluate_model, train

    assert train.generate_questions is mcqgen.qg.generate_questions
    assert evaluate_model.generate_questions is mcqgen.qg.generate_questions


def test_importing_qg_does_not_import_transformers() -> None:
    code = "import sys, mcqgen.qg; print('transformers' in sys.modules, 'torch' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT
    )
    assert result.stdout.split() == ["False", "False"]

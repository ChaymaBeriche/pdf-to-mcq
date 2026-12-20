import pytest

from mcqgen.qg_format import highlight_answer


@pytest.mark.parametrize(
    ("context", "answer", "expected"),
    [
        ("Curie won in 1903 in Paris.", "1903", "Curie won in <hl> 1903 <hl> in Paris."),
        ("Curie won it.", "Curie", "<hl> Curie <hl> won it."),
        ("She lived in Paris", "Paris", "She lived in <hl> Paris <hl>"),
        ("Paris", "Paris", "<hl> Paris <hl>"),
        ("Her prize (1903), shared.", "1903", "Her prize ( <hl> 1903 <hl> ), shared."),
        ("won  in   1903 \n in Paris", "1903", "won  in <hl> 1903 <hl> in Paris"),
    ],
    ids=["middle", "start", "end", "whole", "punctuation", "extra-spaces"],
)
def test_highlight_answer(context: str, answer: str, expected: str) -> None:
    result = highlight_answer(context, answer, context.index(answer))

    assert result == "generate question: " + expected


def test_highlight_answer_uses_the_offset_for_repeated_text() -> None:
    assert highlight_answer("one two one", "one", 8) == "generate question: one two <hl> one <hl>"


@pytest.mark.parametrize(("answer", "start"), [("Paris", 1), ("Paris", -5), ("", 0), (" ", 2)])
def test_highlight_answer_rejects_invalid_answers(answer: str, start: int) -> None:
    with pytest.raises(ValueError):
        highlight_answer("In Paris", answer, start)

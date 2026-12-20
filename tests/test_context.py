import pytest

from mcqgen.context import answer_window

SENTENCES = [f"Sentence {name} is here." for name in ("one", "two", "three", "four", "five")]
CONTEXT = " ".join(SENTENCES)


def window(answer: str, n_neighbors: int = 1) -> str:
    """Return the window of an answer, after checking that the new offset is right."""
    start = CONTEXT.index(answer)
    text, new_start = answer_window(CONTEXT, start, start + len(answer), n_neighbors)
    assert text[new_start : new_start + len(answer)] == answer
    return text


@pytest.mark.parametrize(
    ("answer", "first", "last"),
    [
        ("three", 1, 4),
        ("one", 0, 2),
        ("five", 3, 5),
        ("two is here. Sentence three", 0, 4),
        (CONTEXT, 0, 5),
    ],
    ids=["middle", "first-sentence", "last-sentence", "two-sentences", "everything"],
)
def test_window_keeps_one_neighbor_on_each_side(answer: str, first: int, last: int) -> None:
    assert window(answer) == " ".join(SENTENCES[first:last])


def test_window_without_neighbors() -> None:
    assert window("three", n_neighbors=0) == SENTENCES[2]


def test_window_includes_an_answer_ending_with_the_space_between_sentences() -> None:
    assert window("three is here. ", n_neighbors=0) == SENTENCES[2] + " "


@pytest.mark.parametrize(
    ("start", "end", "n_neighbors"),
    [(-1, 3, 1), (3, 3, 1), (0, len(CONTEXT) + 1, 1), (0, 3, -1)],
)
def test_window_rejects_invalid_arguments(start: int, end: int, n_neighbors: int) -> None:
    with pytest.raises(ValueError):
        answer_window(CONTEXT, start, end, n_neighbors)

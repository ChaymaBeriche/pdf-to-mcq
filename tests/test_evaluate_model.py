"""Tests of the evaluation script that need no GPU, model, metric or real data."""

from pathlib import Path

import pytest

from training.evaluate_model import common_ids, ids_digest, model_name, rows_to_evaluate, run_name

WINDOW_IDS = ["q1", "q2", "q3", "q4", "q5"]
PARAGRAPH_IDS = ["q4", "q2", "q5", "q1"]  # q3 is missing and the order differs.


def test_common_ids_keeps_the_ids_of_every_split() -> None:
    assert common_ids([WINDOW_IDS, PARAGRAPH_IDS]) == {"q1", "q2", "q4", "q5"}
    assert common_ids([WINDOW_IDS]) == set(WINDOW_IDS)


def test_common_ids_rejects_duplicates_and_no_input() -> None:
    with pytest.raises(ValueError, match="twice"):
        common_ids([WINDOW_IDS, ["q1", "q1"]])
    with pytest.raises(ValueError, match="no id lists"):
        common_ids([])


def test_both_input_types_keep_the_same_questions() -> None:
    keep = common_ids([WINDOW_IDS, PARAGRAPH_IDS])

    window_rows = rows_to_evaluate(WINDOW_IDS, keep, limit=None)
    paragraph_rows = rows_to_evaluate(PARAGRAPH_IDS, keep, limit=None)

    assert window_rows == [0, 1, 3, 4]  # In dataset order.
    assert {WINDOW_IDS[i] for i in window_rows} == {PARAGRAPH_IDS[i] for i in paragraph_rows}


def test_limit_with_common_ids_keeps_the_same_questions_whatever_the_order() -> None:
    keep = common_ids([WINDOW_IDS, PARAGRAPH_IDS])

    window = [WINDOW_IDS[i] for i in rows_to_evaluate(WINDOW_IDS, keep, limit=2)]
    paragraph = [PARAGRAPH_IDS[i] for i in rows_to_evaluate(PARAGRAPH_IDS, keep, limit=2)]

    assert set(window) == set(paragraph) == {"q1", "q2"}
    assert ids_digest(window) == ids_digest(paragraph)


@pytest.mark.parametrize(
    ("limit", "expected"), [(None, [0, 1, 2, 3, 4]), (2, [0, 1]), (9, [0, 1, 2, 3, 4])]
)
def test_limit_without_common_ids_takes_the_first_rows(
    limit: int | None, expected: list[int]
) -> None:
    assert rows_to_evaluate(WINDOW_IDS, None, limit) == expected


def test_ids_digest_depends_on_the_set_only() -> None:
    assert ids_digest(["b", "a"]) == ids_digest(["a", "b"])
    assert ids_digest(["a"]) != ids_digest(["a", "b"])


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("outputs/t5-small-window/final", "t5-small-window"),
        ("outputs/t5-small-window/final/", "t5-small-window"),
        ("outputs/t5-small-window/checkpoint-500", "t5-small-window-checkpoint-500"),
        ("models/my-model", "my-model"),
    ],
)
def test_model_name(path: str, expected: str) -> None:
    assert model_name(Path(path)) == expected


def test_run_name() -> None:
    model = Path("outputs/t5-small-window/final")

    assert run_name(model, Path("data/processed/paragraph"), None) == (
        "t5-small-window__on__paragraph"
    )
    assert run_name(model, Path("data/processed/window/"), None) == "t5-small-window__on__window"
    assert run_name(model, Path("data/processed/window"), 100) == (
        "t5-small-window__on__window__limit100"
    )

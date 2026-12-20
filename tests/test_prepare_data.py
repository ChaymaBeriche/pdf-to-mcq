from collections import Counter

import pytest

from training.prepare_data import (
    MAX_INPUT_TOKENS,
    answer_is_truncated,
    assert_no_title_overlap,
    build_examples,
    drop_duplicates,
    drop_junk_questions,
    most_common_answer,
    process_split,
    repair_offset,
    split_by_title,
)

HL_ID = 99


def make_row(context: str, answers: list[tuple[str, int]], title: str = "T") -> dict:
    return {
        "id": "1",
        "title": title,
        "context": context,
        "question": " Who? ",
        "answers": {
            "text": [text for text, _ in answers],
            "answer_start": [start for _, start in answers],
        },
    }


@pytest.mark.parametrize(
    ("text", "start", "expected"),
    [
        ("cat", 0, 0),
        ("cat", 8, 8),
        ("cat", 2, 0),
        ("cat", 7, 8),
        ("cat", -3, 0),
        ("cat", 500, 16),
        ("bird", 0, None),
        ("", 0, None),
    ],
)
def test_repair_offset(text: str, start: int, expected: int | None) -> None:
    assert repair_offset("cat dog cat dog cat", text, start) == expected


def test_build_examples_counts_fixed_and_dropped() -> None:
    counts: Counter[str] = Counter()
    rows = [
        make_row("A cat sat.", [("cat", 2)]),
        make_row("A cat sat.", [("cat", 3)]),
        make_row("A cat sat.", [("bird", 2)]),
    ]

    examples = build_examples(rows, "paragraph", counts)

    assert [e["input_text"] for e in examples] == ["generate question: A <hl> cat <hl> sat."] * 2
    assert examples[0]["target_text"] == "Who?"
    assert counts["answers_offset_fixed"] == 1
    assert counts["dropped_answer_not_found"] == 1


def test_build_examples_window_mode_shortens_the_context() -> None:
    context = "One is here. Two is here. Three is here. Four is here."
    row = make_row(context, [("Four", context.index("Four"))])

    [example] = build_examples([row], "window", Counter())

    assert example["input_text"] == "generate question: Three is here. <hl> Four <hl> is here."


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        ([("a", 1), ("b", 2), ("b", 5)], ("b", 2)),
        ([("b", 2), ("a", 1)], ("b", 2)),
        ([("c", 3), ("b", 2), ("a", 1), ("a", 1), ("b", 2)], ("b", 2)),
    ],
    ids=["majority", "all-tied", "two-tied"],
)
def test_most_common_answer(answers: list[tuple[str, int]], expected: tuple[str, int]) -> None:
    assert most_common_answer(answers) == expected


def test_split_by_title_has_no_overlap_and_is_reproducible() -> None:
    rows = [make_row("x", [("x", 0)], title=f"article {i % 20}") for i in range(100)]

    splits = split_by_title(rows, val_fraction=0.1, seed=42)

    titles = {name: {row["title"] for row in split} for name, split in splits.items()}
    assert titles["train"].isdisjoint(titles["validation"])
    assert (len(titles["train"]), len(titles["validation"])) == (18, 2)
    assert (len(splits["train"]), len(splits["validation"])) == (90, 10)
    assert_no_title_overlap(splits)
    assert split_by_title(rows[::-1], 0.1, 42)["validation"] == splits["validation"][::-1]


def test_assert_no_title_overlap_detects_a_shared_title() -> None:
    row = make_row("x", [("x", 0)])

    with pytest.raises(AssertionError, match="both train and test"):
        assert_no_title_overlap({"train": [row], "test": [row]})


@pytest.mark.parametrize(
    ("closing_marker", "length", "expected"),
    [
        (MAX_INPUT_TOKENS - 2, MAX_INPUT_TOKENS, False),
        (MAX_INPUT_TOKENS - 2, MAX_INPUT_TOKENS + 50, False),
        (MAX_INPUT_TOKENS - 1, MAX_INPUT_TOKENS + 50, True),
    ],
    ids=["fits", "only-the-end-is-cut", "marker-is-cut"],
)
def test_answer_is_truncated(closing_marker: int, length: int, expected: bool) -> None:
    input_ids = [0] * length
    input_ids[closing_marker - 3] = input_ids[closing_marker] = HL_ID

    assert answer_is_truncated(input_ids, HL_ID) is expected


class FakeTokenizer:
    """Give one id per word, so that no real tokenizer is needed."""

    def convert_tokens_to_ids(self, token: str) -> int:
        return HL_ID

    def __call__(self, texts: list[str], verbose: bool) -> dict[str, list[list[int]]]:
        return {"input_ids": [[HL_ID if w == "<hl>" else 0 for w in t.split()] for t in texts]}


def make_example(example_id: str, input_text: str, target_text: str) -> dict:
    return {"id": example_id, "input_text": input_text, "target_text": target_text}


@pytest.mark.parametrize(
    ("question", "kept"),
    [
        ("dd", False),
        ("Who is it", False),
        ("Who is it?", True),
        ("Photosynthesis happens?", False),
        ("Where   exactly?", False),
        ("Who discovered radium?", True),
    ],
    ids=["junk", "9-chars", "10-chars", "2-words", "2-words-extra-spaces", "3-words"],
)
def test_drop_junk_questions(question: str, kept: bool) -> None:
    counts: Counter[str] = Counter()

    result = drop_junk_questions([make_example("1", "input", question)], counts)

    assert len(result) == int(kept)
    assert counts["dropped_junk_question"] == int(not kept)


def test_drop_duplicates_keeps_the_first_of_each_exact_pair() -> None:
    counts: Counter[str] = Counter()
    examples = [
        make_example("first", "input a", "question a"),
        make_example("other-target", "input a", "question b"),
        make_example("copy", "input a", "question a"),
        make_example("other-input", "input b", "question a"),
        make_example("second-copy", "input a", "question a"),
    ]

    result = drop_duplicates(examples, counts)

    assert [example["id"] for example in result] == ["first", "other-target", "other-input"]
    assert counts["dropped_duplicate"] == 2


@pytest.mark.parametrize(
    ("split", "expected_ids", "junk", "duplicates"),
    [
        ("train", ["good"], 1, 1),
        ("validation", ["good"], 1, 1),
        ("test", ["good", "copy", "junk"], 0, 0),
    ],
)
def test_only_train_and_validation_are_filtered(
    split: str, expected_ids: list[str], junk: int, duplicates: int
) -> None:
    row = make_row("A cat sat.", [("cat", 2)])
    rows = [
        row | {"id": "good", "question": "Which animal sat?"},
        row | {"id": "copy", "question": "Which animal sat?"},
        row | {"id": "junk", "question": "dd"},
    ]

    examples, stats = process_split(split, rows, "paragraph", FakeTokenizer())

    assert [example["id"] for example in examples] == expected_ids
    assert stats["dropped_junk_question"] == junk
    assert stats["dropped_duplicate"] == duplicates
    assert stats["final_examples"] == len(expected_ids)

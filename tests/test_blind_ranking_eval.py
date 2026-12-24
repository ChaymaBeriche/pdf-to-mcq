"""Tests for the scoring side of scripts/blind_ranking_eval.py, on a synthetic key."""

import pytest

from scripts.blind_ranking_eval import check_labels, parse_labels, report, score

# Five sentences, k = 3:
#   tfidf        -> 1, 2, 3
#   centrality   -> 2, 3, 4
#   combined_mmr -> 1, 3, 5
KEY = {
    "k": 3,
    "sentences": {
        "1": {"methods": ["tfidf", "combined_mmr"], "text": "Sentence one."},
        "2": {"methods": ["tfidf", "centrality"], "text": "Sentence two."},
        "3": {"methods": ["tfidf", "centrality", "combined_mmr"], "text": "Sentence three."},
        "4": {"methods": ["centrality"], "text": "Sentence four."},
        "5": {"methods": ["combined_mmr"], "text": "Sentence five."},
    },
}

SHEET = """# Blind ranking evaluation: synthetic.pdf, section 0

Write G or J after each "Label:".

## 1

Sentence one.

Label: G

## 2

Sentence two.

Label: j

## 3

Sentence three.

Label:   g

## 4

Sentence four.

Label: J

## 5

Sentence five.

Label: G
"""


def test_parse_labels_reads_each_numbered_label() -> None:
    assert parse_labels(SHEET) == {1: "G", 2: "J", 3: "G", 4: "J", 5: "G"}


def test_parse_labels_keeps_empty_labels() -> None:
    assert parse_labels("## 1\n\nText.\n\nLabel:\n\n## 2\n\nText.\n\nLabel: G\n") == {
        1: "",
        2: "G",
    }


def test_label_line_in_the_header_is_ignored() -> None:
    assert parse_labels('Fill in each "Label:" line.\nLabel: G\n\n## 1\n\nLabel: J\n') == {1: "J"}


def test_check_labels_reports_missing_invalid_and_unknown() -> None:
    labels = {1: "G", 2: "", 3: "X", 4: "J", 6: "G"}  # 5 missing
    assert check_labels(labels, KEY) == [
        "sentence 5: no label",
        "sentence 2: label '' is not G or J",
        "sentence 3: label 'X' is not G or J",
        "sentence 6: not in the key",
    ]
    assert check_labels(parse_labels(SHEET), KEY) == []


def test_score_counts_good_sentences_per_method() -> None:
    result = score(parse_labels(SHEET), KEY)
    methods = result["methods"]
    assert methods["tfidf"] == {"good": 2, "picked": 3, "precision": pytest.approx(2 / 3)}
    assert methods["centrality"] == {"good": 1, "picked": 3, "precision": pytest.approx(1 / 3)}
    assert methods["combined_mmr"] == {"good": 3, "picked": 3, "precision": pytest.approx(1.0)}


def test_score_counts_sentences_shared_by_each_pair() -> None:
    assert score(parse_labels(SHEET), KEY)["shared"] == {
        "tfidf & centrality": 2,  # 2, 3
        "tfidf & combined_mmr": 2,  # 1, 3
        "centrality & combined_mmr": 1,  # 3
    }


def test_precision_divides_by_k_when_a_method_picked_fewer() -> None:
    key = {
        "k": 3,
        "sentences": {
            "1": {"methods": ["tfidf", "centrality", "combined_mmr"], "text": "One."},
            "2": {"methods": ["tfidf", "centrality", "combined_mmr"], "text": "Two."},
        },
    }
    result = score({1: "G", 2: "G"}, key)
    assert result["methods"]["tfidf"] == {"good": 2, "picked": 2, "precision": pytest.approx(2 / 3)}
    assert "(only 2 picked)" in report(result)


def test_report_lists_every_method_and_pair() -> None:
    text = report(score(parse_labels(SHEET), KEY))
    assert "combined_mmr   3/3 G  precision@3 = 1.00" in text
    assert "tfidf & centrality" in text

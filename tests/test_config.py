"""Tests for the central pipeline configuration."""

from pathlib import Path

import pytest

from mcqgen.config import (
    DEFAULT_CONFIG_PATH,
    ConfigError,
    PipelineConfig,
    QGConfig,
    config_from_dict,
    load_config,
)
from mcqgen.filtering import FilterConfig
from mcqgen.qg import DEFAULT_MODEL_PATH, PROJECT_ROOT
from mcqgen.ranking import RankingConfig


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "pipeline.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_shipped_config_holds_the_code_defaults() -> None:
    assert load_config(DEFAULT_CONFIG_PATH) == PipelineConfig()


def test_default_qg_model_path() -> None:
    assert PipelineConfig().qg.model_path == "outputs/t5-base-window/final"
    assert PipelineConfig().qg.resolved_model_path() == DEFAULT_MODEL_PATH


def test_relative_model_path_is_relative_to_project_root(tmp_path: Path) -> None:
    assert QGConfig("models/qg").resolved_model_path() == PROJECT_ROOT / "models" / "qg"
    assert QGConfig(str(tmp_path)).resolved_model_path() == tmp_path


def test_empty_file_gives_defaults(tmp_path: Path) -> None:
    assert load_config(write(tmp_path, "")) == PipelineConfig()


def test_override_keeps_other_defaults(tmp_path: Path) -> None:
    config = load_config(
        write(tmp_path, '[ranking]\nmmr_lambda = 0.9\n\n[qg]\nmodel_path = "elsewhere"\n')
    )

    assert config.ranking == RankingConfig(mmr_lambda=0.9)
    assert config.qg.model_path == "elsewhere"
    assert config.filtering == FilterConfig()
    assert config.extraction == PipelineConfig().extraction


def test_int_is_accepted_for_a_float() -> None:
    config = config_from_dict({"filtering": {"min_f1": 1}})

    assert config.filtering.min_f1 == 1.0
    assert isinstance(config.filtering.min_f1, float)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"rankin": {}}, r"unknown section \[rankin\]; known sections: quiz, extraction,"),
        ({"ranking": {"mmr_lambada": 0.5}}, r"unknown key 'mmr_lambada' in \[ranking\]"),
        ({"ranking": 3}, r"\[ranking\] must be a table"),
        ({"ranking": {"mmr_lambda": "high"}}, r"\[ranking\] mmr_lambda must be float, got str"),
        ({"filtering": {"max_attempts": 2.5}}, r"max_attempts must be int, got float"),
        ({"filtering": {"max_attempts": True}}, r"max_attempts must be int, got bool"),
        ({"quiz": {"oversample": 0.5}}, r"\[quiz\] oversample must be at least 1, got 0.5"),
        ({"quiz": {"order": "alphabetical"}}, r"\[quiz\] order must be one of page, ranking"),
    ],
)
def test_bad_config_raises_a_clear_error(data: dict, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        config_from_dict(data)


def test_unknown_key_error_names_the_file(tmp_path: Path) -> None:
    path = write(tmp_path, "[distractors]\ncount = 3\ncolour = 'red'\n")

    with pytest.raises(
        ConfigError, match=r"pipeline\.toml: unknown key 'colour' in \[distractors\]"
    ):
        load_config(path)


def test_missing_or_invalid_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="config file not found"):
        load_config(tmp_path / "absent.toml")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_config(write(tmp_path, "[ranking\n"))


def test_quiz_defaults_and_override() -> None:
    assert (PipelineConfig().quiz.oversample, PipelineConfig().quiz.order) == (2.0, "page")
    config = config_from_dict({"quiz": {"oversample": 1, "order": "ranking"}})
    assert (config.quiz.oversample, config.quiz.order) == (1.0, "ranking")

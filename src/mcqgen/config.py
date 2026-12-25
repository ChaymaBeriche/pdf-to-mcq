"""The pipeline's settings in one place, read from a TOML file (configs/pipeline.toml).

``PipelineConfig`` groups the stages' own config dataclasses, one TOML table per stage:

    [quiz]            QuizConfig           [qg]           QGConfig
    [extraction]      ExtractionConfig     [qa]           QAConfig
    [segmentation]    SegmentationConfig   [filtering]    FilterConfig
    [ranking]         RankingConfig        [distractors]  DistractorConfig
    [answers]         AnswerConfig         [review]       ReviewConfig (the app's review)

A missing table or key keeps its default; an unknown table or key, or a value of the wrong
type or out of range, raises ``ConfigError`` naming it, so a typo never passes silently.
"""

import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from mcqgen.answers import AnswerConfig
from mcqgen.distractors import DistractorConfig
from mcqgen.extraction import ExtractionConfig
from mcqgen.filtering import QA_MODEL, FilterConfig
from mcqgen.qg import DEFAULT_MODEL_PATH, PROJECT_ROOT
from mcqgen.ranking import RankingConfig
from mcqgen.review import ReviewConfig
from mcqgen.segmentation import SegmentationConfig

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "pipeline.toml"


class ConfigError(ValueError):
    """The configuration file is missing, unreadable or has an unknown or ill-typed key."""


PAGE_ORDER = "page"
RANKING_ORDER = "ranking"
ORDERS = (PAGE_ORDER, RANKING_ORDER)


@dataclass(frozen=True)
class QuizConfig:
    """How many candidates to build and how to order the finished MCQs.

    Attributes:
        oversample: ``ceil(oversample * n)`` sentences are selected and taken through the
            pipeline, so that ``n`` MCQs survive the drops; the ``n`` best-ranked are kept.
            At least 1 (1 builds exactly ``n`` candidates).
        order: "page" sorts the MCQs by page, then by position on the page; "ranking"
            keeps the order of selection (section, then MMR rank).
    """

    oversample: float = 2.0
    order: str = PAGE_ORDER

    def __post_init__(self) -> None:
        if self.oversample < 1:
            raise ValueError(f"oversample must be at least 1, got {self.oversample}")
        if self.order not in ORDERS:
            raise ValueError(f"order must be one of {', '.join(ORDERS)}, got {self.order!r}")


@dataclass(frozen=True)
class QGConfig:
    """Attributes:
    model_path: folder of the fine-tuned question generation model (with its
        train_config.toml); a relative path is relative to the project root.
    """

    model_path: str = DEFAULT_MODEL_PATH.relative_to(PROJECT_ROOT).as_posix()

    def resolved_model_path(self) -> Path:
        path = Path(self.model_path)
        return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class QAConfig:
    """The extractive QA model of the question filter (``filtering.QAModel``'s arguments)."""

    model_name: str = QA_MODEL
    batch_size: int = 32
    max_length: int = 512
    max_answer_tokens: int = 30


@dataclass(frozen=True)
class PipelineConfig:
    """Every stage's settings; field names are the TOML table names."""

    quiz: QuizConfig = field(default_factory=QuizConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    ranking: RankingConfig = field(default_factory=RankingConfig)
    answers: AnswerConfig = field(default_factory=AnswerConfig)
    qg: QGConfig = field(default_factory=QGConfig)
    qa: QAConfig = field(default_factory=QAConfig)
    filtering: FilterConfig = field(default_factory=FilterConfig)
    distractors: DistractorConfig = field(default_factory=DistractorConfig)
    review: ReviewConfig = field(default_factory=ReviewConfig)

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return asdict(self)


def _check_type(where: str, value: Any, default: Any) -> Any:
    """``value`` if it has the type of ``default`` (an int is accepted for a float)."""
    expected = type(default)
    if expected is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    if isinstance(value, expected) and (expected is bool or not isinstance(value, bool)):
        return value
    raise ConfigError(f"{where} must be {expected.__name__}, got {type(value).__name__} {value!r}")


def config_from_dict(data: Mapping[str, Any], source: str = "config") -> PipelineConfig:
    """Build a ``PipelineConfig`` from parsed TOML; ``source`` names it in error messages."""
    sections = {f.name: f for f in fields(PipelineConfig)}
    defaults = PipelineConfig()
    built = {}
    for name, table in data.items():
        if name not in sections:
            raise ConfigError(
                f"{source}: unknown section [{name}]; known sections: {', '.join(sections)}"
            )
        if not isinstance(table, Mapping):
            raise ConfigError(f"{source}: [{name}] must be a table, got {table!r}")
        stage_default = getattr(defaults, name)
        keys = {f.name for f in fields(stage_default)}
        values = {}
        for key, value in table.items():
            if key not in keys:
                raise ConfigError(
                    f"{source}: unknown key {key!r} in [{name}]; "
                    f"known keys: {', '.join(sorted(keys))}"
                )
            values[key] = _check_type(
                f"{source}: [{name}] {key}", value, getattr(stage_default, key)
            )
        try:
            built[name] = replace(stage_default, **values)
        except ValueError as error:
            raise ConfigError(f"{source}: [{name}] {error}") from None
    return PipelineConfig(**built)


def load_config(path: str | Path | None = None) -> PipelineConfig:
    """Read a pipeline config file. Without ``path``, read configs/pipeline.toml, or use
    the defaults if it does not exist."""
    if path is None:
        if not DEFAULT_CONFIG_PATH.exists():
            return PipelineConfig()
        path = DEFAULT_CONFIG_PATH
    path = Path(path)
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path}: invalid TOML: {error}") from None
    return config_from_dict(data, source=str(path))

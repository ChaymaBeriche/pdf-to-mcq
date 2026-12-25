"""Generate a question for each selected sentence and its answer with the fine-tuned T5.

The model was trained on SQuAD answer windows: the answer's sentence and one sentence on
each side, the answer highlighted by ``qg_format.highlight_answer``. Inference rebuilds the
same input: the selected sentence with its previous and next sentence of the same section,
and the input string comes only from ``highlight_answer``, the format shared with training.

The batched beam-search generation (``generate_questions``) lives here and training imports
it, so training, evaluation and the pipeline generate the same way. This module never imports
from ``training/``; ``transformers`` and ``torch`` are imported only when a model is loaded
or used, so that importing the package stays fast.
"""

import os
import re
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from mcqgen.qg_format import HL_TOKEN, highlight_answer
from mcqgen.schemas import AnswerSpan, GeneratedQuestion, Sentence

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "outputs" / "t5-base-window" / "final"
CONFIG_FILE = "train_config.toml"

# Neighbours dropped for one of these reasons are garbage (formula lines, unsplit tables,
# e-mail or URL lines) and would only confuse the model: the window skips past them.
SKIPPED_NEIGHBOUR_REASONS = frozenset({"not_real_words", "contact_info"})

# Generates the texts of one batch.
BatchGenerator = Callable[[list[str]], list[str]]


class GenerationSettingsLike(Protocol):
    """What generation reads from a config: training's TrainConfig or GenerationSettings."""

    @property
    def max_source_length(self) -> int: ...
    @property
    def max_target_length(self) -> int: ...
    @property
    def num_beams(self) -> int: ...
    @property
    def no_repeat_ngram_size(self) -> int: ...
    @property
    def per_device_batch_size(self) -> int: ...


@dataclass(frozen=True)
class GenerationSettings:
    """The generation settings of a trained model, read from its train_config.toml.

    Attributes:
        max_source_length: inputs are truncated to this many tokens.
        max_target_length: a question has at most this many new tokens.
        num_beams: beam search width.
        no_repeat_ngram_size: no n-gram of this size is generated twice.
        per_device_batch_size: inputs per generation batch.
    """

    max_source_length: int
    max_target_length: int
    num_beams: int
    no_repeat_ngram_size: int
    per_device_batch_size: int

    @classmethod
    def from_toml(cls, path: Path) -> "GenerationSettings":
        """Read the generation keys of a training config; the other keys are ignored."""
        with path.open("rb") as file:
            values = tomllib.load(file)
        return cls(**{name: values[name] for name in cls.__dataclass_fields__})


# --- Batched generation (shared with training) -----------------------------------------------


def in_batches(
    texts: Sequence[str],
    batch_size: int,
    generate_batch: BatchGenerator,
    show_progress: bool = True,
) -> list[str]:
    """Run ``generate_batch`` on consecutive batches of ``texts``; one output per text. A
    progress bar is shown unless ``show_progress`` is False."""
    from tqdm.auto import tqdm

    outputs: list[str] = []
    batches = range(0, len(texts), batch_size)
    for i in tqdm(batches, desc="Generating", leave=False, disable=not show_progress):
        batch = list(texts[i : i + batch_size])
        generated = generate_batch(batch)
        if len(generated) != len(batch):
            raise ValueError(f"{len(generated)} outputs for a batch of {len(batch)} inputs")
        outputs += generated
    return outputs


def generate_batch(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    texts: list[str],
    config: GenerationSettingsLike,
) -> list[str]:
    """Generate one text per input of a single batch with beam search."""
    import torch

    batch = tokenizer(
        texts,
        max_length=config.max_source_length,
        truncation=True,
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            max_new_tokens=config.max_target_length,
            num_beams=config.num_beams,
            no_repeat_ngram_size=config.no_repeat_ngram_size,
        )
    return tokenizer.batch_decode(output, skip_special_tokens=True)


def generate_questions(
    model: "PreTrainedModel",
    tokenizer: "PreTrainedTokenizerBase",
    inputs: Sequence[str],
    config: GenerationSettingsLike,
) -> list[str]:
    """Generate one question per input text with beam search."""
    model.eval()
    batch = partial(generate_batch, model, tokenizer, config=config)
    questions = in_batches(inputs, config.per_device_batch_size, batch)
    return [question.strip() for question in questions]


# --- Windows and inputs ----------------------------------------------------------------------


@dataclass(frozen=True)
class QGInput:
    """One question to generate: the sentence, its answer, the window and the model input.

    Attributes:
        sentence: the selected sentence.
        answer: the answer, with offsets inside ``sentence.text``.
        window: previous sentence + sentence + next sentence, joined by single spaces.
        answer_start: offset of the answer inside ``window``.
        text: the model input, ``highlight_answer(window, answer.text, answer_start)``.
    """

    sentence: Sentence
    answer: AnswerSpan
    window: str
    answer_start: int
    text: str


def _neighbour(section: list[Sentence], index: int, step: int) -> Sentence | None:
    """The nearest sentence from ``index`` in direction ``step`` that is not garbage."""
    index += step
    while 0 <= index < len(section):
        if section[index].drop_reason not in SKIPPED_NEIGHBOUR_REASONS:
            return section[index]
        index += step
    return None


def build_window(sentence: Sentence, sentences: Sequence[Sentence]) -> tuple[str, int]:
    """The sentence with its previous and next sentence, and its offset in that window.

    Neighbours come from the same section in reading order (``Sentence.position``); one
    dropped as ``not_real_words`` or ``contact_info`` is skipped for the next one beyond it.
    Other dropped sentences, such as a short slide title, are kept as context. ``sentences``
    is the whole document's, kept and dropped, as segmentation returns them.
    """
    section = sorted(
        (s for s in sentences if s.section_index == sentence.section_index),
        key=lambda s: s.position,
    )
    index = next((i for i, s in enumerate(section) if s is sentence), None)
    if index is None:
        raise ValueError(f"sentence not among the document's sentences: {sentence.text!r}")
    previous = _neighbour(section, index, -1)
    following = _neighbour(section, index, +1)
    before = f"{previous.text} " if previous is not None else ""
    after = f" {following.text}" if following is not None else ""
    return before + sentence.text + after, len(before)


def build_input(sentence: Sentence, answer: AnswerSpan, sentences: Sequence[Sentence]) -> QGInput:
    """The window around the sentence and the model input highlighting the answer in it."""
    window, offset = build_window(sentence, sentences)
    answer_start = offset + answer.start
    return QGInput(
        sentence=sentence,
        answer=answer,
        window=window,
        answer_start=answer_start,
        text=highlight_answer(window, answer.text, answer_start),
    )


def normalise_question(text: str) -> str:
    """Collapse whitespace and end with a single "?" (replacing a final "." or similar)."""
    question = " ".join(text.split())
    question = re.sub(r"[\s.!,;:?]+$", "", question)
    return f"{question}?"


# --- Generator -------------------------------------------------------------------------------


class QuestionGenerator:
    """The fine-tuned question generation model, loaded once.

    ``batch_generator`` replaces the model (for tests): it takes one batch of input strings
    and returns one question per input. ``settings`` defaults to the generation keys of the
    model folder's train_config.toml. ``show_progress`` shows a progress bar over batches.
    """

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        settings: GenerationSettings | None = None,
        batch_generator: BatchGenerator | None = None,
        show_progress: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.show_progress = show_progress
        self.settings = settings or GenerationSettings.from_toml(self.model_path / CONFIG_FILE)
        self.device = "fake"
        if batch_generator is None:
            batch_generator = self._load()
        self._generate_batch = batch_generator

    def _load(self) -> BatchGenerator:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if tokenizer.convert_tokens_to_ids(HL_TOKEN) == tokenizer.unk_token_id:
            raise ValueError(f"the tokenizer in {self.model_path} does not know {HL_TOKEN}")
        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_path).to(self.device)
        model.eval()
        return partial(generate_batch, model, tokenizer, config=self.settings)

    def generate(self, items: Sequence[QGInput]) -> list[GeneratedQuestion]:
        """One question per item, in order, generated in batches of the configured size."""
        texts = [item.text for item in items]
        questions = in_batches(
            texts, self.settings.per_device_batch_size, self._generate_batch, self.show_progress
        )
        return [
            GeneratedQuestion(
                question=normalise_question(question),
                answer=item.answer,
                window=item.window,
                window_answer_start=item.answer_start,
                sentence=item.sentence,
            )
            for item, question in zip(items, questions, strict=True)
        ]

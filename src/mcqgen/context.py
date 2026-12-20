"""Reduce a context to the sentences around an answer."""

from functools import lru_cache

import spacy
from spacy.language import Language


@lru_cache(maxsize=1)
def _sentencizer() -> Language:
    """Return a blank English pipeline that only splits sentences, using punctuation rules."""
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    return nlp


@lru_cache(maxsize=256)
def _sentence_spans(context: str) -> tuple[tuple[int, int], ...]:
    """Return the (start, end) character offsets of each sentence.

    Cached because several questions are usually asked about the same context.
    """
    return tuple((sent.start_char, sent.end_char) for sent in _sentencizer()(context).sents)


def answer_window(
    context: str, answer_start: int, answer_end: int, n_neighbors: int = 1
) -> tuple[str, int]:
    """Keep the sentences that overlap the answer, plus ``n_neighbors`` on each side.

    Args:
        context: the full text.
        answer_start: offset of the first character of the answer.
        answer_end: offset just after the last character of the answer.
        n_neighbors: number of extra sentences to keep before and after the answer.

    Returns:
        The window, an exact slice of ``context``, and the answer's start offset inside it.

    Raises:
        ValueError: if the answer offsets or ``n_neighbors`` are invalid.
    """
    if not 0 <= answer_start < answer_end <= len(context):
        raise ValueError(f"invalid answer offsets: ({answer_start}, {answer_end})")
    if n_neighbors < 0:
        raise ValueError(f"n_neighbors must not be negative: {n_neighbors}")

    spans = _sentence_spans(context)
    overlapping = [
        i for i, (start, end) in enumerate(spans) if start < answer_end and end > answer_start
    ]
    if not overlapping:
        raise ValueError("the answer only covers whitespace between sentences")
    first = max(overlapping[0] - n_neighbors, 0)
    last = min(overlapping[-1] + n_neighbors, len(spans) - 1)

    # Spans leave out the space after a sentence, so make sure the answer is fully included.
    window_start = min(spans[first][0], answer_start)
    window_end = max(spans[last][1], answer_end)
    return context[window_start:window_end], answer_start - window_start

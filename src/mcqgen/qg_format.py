"""Input format of the question-generation model, shared by training and inference.

Both sides must build exactly the same string, so this module is the only place where the
format is defined. It must never import anything from ``training/``.
"""

HL_TOKEN = "<hl>"
TASK_PREFIX = "generate question: "


def highlight_answer(context: str, answer_text: str, answer_start: int) -> str:
    """Return the model input: the task prefix, then the context with its answer highlighted.

    Exactly one space separates each marker from the text around it, whatever the original
    spacing or punctuation was: ``"(1903)"`` becomes ``"( <hl> 1903 <hl> )"``.

    Raises:
        ValueError: if the answer is blank or is not located at ``answer_start``.
    """
    answer_end = answer_start + len(answer_text)
    if not answer_text.strip():
        raise ValueError("the answer is blank")
    if answer_start < 0 or context[answer_start:answer_end] != answer_text:
        raise ValueError(f"answer {answer_text!r} not found at offset {answer_start}")

    before = context[:answer_start].strip()
    after = context[answer_end:].strip()
    parts = (before, HL_TOKEN, answer_text.strip(), HL_TOKEN, after)
    return TASK_PREFIX + " ".join(part for part in parts if part)

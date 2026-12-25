"""Streamlit app: upload a PDF, generate MCQs, review them, take the quiz and export it.

Run from the project root (so that .streamlit/config.toml is read):

    uv run streamlit run app/streamlit_app.py

The logic lives in ``mcqgen.webapp``; this file only draws it. State kept across reruns,
in ``st.session_state``:

    quiz       the last generated Quiz, or None; replaced only by clicking Generate
    quiz_id    increases with each new quiz, so its widgets start fresh
    error      the message of the last failed generation, or None
    excluded   indices of the MCQs excluded from export (from the review checkboxes)
    exports    {"json"|"csv"|"gift": text} served by the download buttons
    submitted  whether the quiz answers were submitted
    attempt    increases with "Try again" (and with each edit), so the answer radios start
               empty
    edits      {MCQ index: review.Edit} saved by the teacher; Quiz and Export use them
    editing    indices of the MCQs whose editor is open
    edit_errors  {MCQ index: [message]} of the last rejected save
"""

import logging
import string

import streamlit as st

from mcqgen import review, webapp
from mcqgen.webapp import md

log = logging.getLogger(__name__)

LETTERS = string.ascii_uppercase

st.set_page_config(page_title="MCQ generator", page_icon=":material/quiz:")

DEFAULTS = {
    "quiz": None,
    "quiz_id": 0,
    "error": None,
    "excluded": set(),
    "exports": {},
    "submitted": False,
    "attempt": 0,
    "edits": {},
    "editing": set(),
    "edit_errors": {},
}
for name, value in DEFAULTS.items():
    st.session_state.setdefault(name, value)
state = st.session_state


@st.cache_resource(show_spinner="Preparing the pipeline...", max_entries=len(webapp.MODELS))
def get_pipeline(model_path: str) -> webapp.QuizMaker:
    """One pipeline per model, kept for the whole server: its models load on first use."""
    return webapp.build_pipeline(model_path)


def new_quiz(quiz) -> None:
    state.quiz = quiz
    state.quiz_id += 1
    state.error = None
    state.excluded = set()
    state.exports = {}
    state.submitted = False
    state.attempt = 0
    state.edits = {}
    state.editing = set()
    state.edit_errors = {}


def failed(message: str) -> None:
    state.quiz = None
    state.error = message
    state.exports = {}


# --- Sidebar -----------------------------------------------------------------------------------

with st.sidebar:
    st.header("Generate a quiz")
    model_label = st.selectbox(
        "Model",
        list(webapp.MODELS),
        index=list(webapp.MODELS).index(webapp.DEFAULT_MODEL),
        key="model",
        help="t5-base writes better questions; t5-small is faster.",
    )
    upload = st.file_uploader("PDF", type=["pdf"], key="upload")
    n_questions = st.slider("Number of questions", 5, 30, 10, key="n_questions")

    data = upload.getvalue() if upload is not None else None
    n_pages: int | None = None
    if data is not None:
        try:
            n_pages = webapp.page_count(data)
        except webapp.AppError as error:
            st.error(str(error))
        else:
            st.caption(f"{n_pages} page{'s' if n_pages != 1 else ''}")

    use_range = st.checkbox("Only some pages", key="use_range", disabled=n_pages is None)
    page_range: tuple[int, int] | None = None
    range_error: str | None = None
    if use_range and n_pages is not None:
        left, right = st.columns(2)
        first = left.number_input("From page", min_value=1, value=1, step=1, key="first_page")
        last = right.number_input("To page", min_value=1, value=n_pages, step=1, key="last_page")
        page_range = (int(first), int(last))
        try:
            webapp.parse_page_range(*page_range, n_pages)
        except webapp.AppError as error:
            range_error = str(error)
            st.error(range_error)

    clicked = st.button(
        "Generate",
        type="primary",
        width="stretch",
        disabled=n_pages is None or range_error is not None,
        key="generate",
    )
    st.caption("The first run loads the models, which can take a minute.")

if clicked and data is not None:
    bar = st.progress(0.0, text="Starting...")

    def show_progress(stage: str, fraction: float) -> None:
        bar.progress(min(max(fraction, 0.0), 1.0), text=webapp.STAGE_LABELS.get(stage, stage))

    try:
        pipeline = get_pipeline(webapp.MODELS[model_label])
        quiz = webapp.generate(
            pipeline,
            data,
            n_questions,
            page_range,
            progress=show_progress,
            source_name=upload.name,
        )
    except webapp.AppError as error:
        failed(str(error))
    except Exception:
        log.exception("generation failed")
        failed(
            "Something went wrong while generating the quiz. The details are in the "
            "terminal running the app."
        )
    else:
        new_quiz(quiz)
    finally:
        bar.empty()

# --- Main area ---------------------------------------------------------------------------------

st.title("MCQ generator")

if state.error:
    st.error(state.error)

quiz = state.quiz
if quiz is None:
    if not state.error:
        st.info(
            "Upload a PDF in the sidebar, choose how many questions you want and click "
            "**Generate**."
        )
    st.stop()

meta, stats = quiz.metadata, quiz.stats
qid = state.quiz_id
st.caption(
    f"{len(quiz.mcqs)} questions from **{md(meta.source)}** "
    f"({md(webapp.describe_pages(meta.page_range).replace('this PDF', 'all pages'))}) "
    f"with {md(meta.qg_model_path)}"
)
if stats.shortfall:
    st.warning(stats.shortfall[:1].upper() + stats.shortfall[1:] + ".")

review_tab, quiz_tab, export_tab, stats_tab = st.tabs(["Review", "Quiz", "Export", "Statistics"])

# --- Review ------------------------------------------------------------------------------------

review_config = webapp.review_config()
current = review.apply_edits(quiz, state.edits)  # what Quiz and Export use
to_check = {
    i: reasons
    for i, mcq in enumerate(current.mcqs)
    if (reasons := review.needs_review(mcq, review_config))
}
EDIT_FIELDS = ("question", "answer", *(f"wrong{n}" for n in range(review.N_DISTRACTORS)))


def edit_keys(i: int) -> dict[str, str]:
    return {name: f"edit-{qid}-{i}-{name}" for name in EDIT_FIELDS}


def start_edit(i: int, keys: dict[str, str], mcq) -> None:
    """Open the editor of MCQ ``i`` filled with its current text."""
    edit = review.Edit.of(mcq)
    texts = (edit.question, edit.answer, *edit.distractors)
    for name, text in zip(EDIT_FIELDS, texts, strict=True):
        st.session_state[keys[name]] = text
    st.session_state.editing.add(i)
    st.session_state.edit_errors.pop(i, None)


def close_edit(i: int) -> None:
    st.session_state.editing.discard(i)
    st.session_state.edit_errors.pop(i, None)


def questions_changed() -> None:
    """The quiz's questions changed: start the quiz again."""
    st.session_state.attempt += 1
    st.session_state.submitted = False


def save_edit(i: int, keys: dict[str, str], original) -> None:
    """Save the editor's text, or keep it open with what is wrong."""
    values = [st.session_state[keys[name]] for name in EDIT_FIELDS]
    edit = review.Edit(values[0], values[1], tuple(values[2:]))
    errors = review.validate_edit(edit)
    if errors:
        st.session_state.edit_errors[i] = errors
        return
    edit = edit.cleaned()
    if edit == review.Edit.of(original):
        st.session_state.edits.pop(i, None)  # saved unchanged: not an edit
    else:
        st.session_state.edits[i] = edit
    close_edit(i)
    questions_changed()


def reset_edit(i: int) -> None:
    st.session_state.edits.pop(i, None)
    close_edit(i)
    questions_changed()


def set_excluded(i: int, key: str) -> None:
    if st.session_state[key]:
        st.session_state.excluded.add(i)
    else:
        st.session_state.excluded.discard(i)


def technical_details(mcq) -> str:
    rows = webapp.explanation_rows(mcq)
    return "| | |\n|---|---|\n" + "\n".join(f"| {md(k)} | {md(v)} |" for k, v in rows)


with review_tab:
    if to_check:
        n = len(to_check)
        st.warning(
            f"{n} question{'s' if n != 1 else ''} may need checking.", icon=":material/warning:"
        )
    else:
        st.success("No question was flagged for checking.", icon=":material/task_alt:")
    only_to_check = st.toggle("Show only questions to check", key="only_to_check")
    shown = [i for i in range(len(current.mcqs)) if not only_to_check or i in to_check]
    if only_to_check and not shown:
        st.info("No question needs checking.")

    for i in shown:
        mcq, original = current.mcqs[i], quiz.mcqs[i]
        with st.container(border=True, key=f"mcq-{qid}-{i}"):
            st.markdown(f"**Q{i + 1}. {md(mcq.question)}**")
            badges = []
            if i in to_check:
                badges.append(":orange-badge[⚠ Check this question]")
            if mcq.edited:
                badges.append(":blue-badge[:material/edit: Edited by you]")
            if badges:
                st.markdown(" ".join(badges))
            if i in to_check:
                st.markdown("\n".join(f"- {review.REVIEW_REASONS[r]}" for r in to_check[i]))

            options = []
            for j, option in enumerate(mcq.options):
                text = f"{LETTERS[j]}. {md(option)}"
                if j == mcq.correct_index:
                    options.append(f"- :green[**{text}**] :material/check_circle:")
                else:
                    options.append(f"- {text}")
            st.markdown("\n".join(options))

            why = review.plain_explanation(original, review_config)
            if why:
                note = " (about the generated version)" if mcq.edited else ""
                st.markdown(f":material/lightbulb: {why}{note}")
            st.markdown(f"**Source, page {mcq.page}:** {md(mcq.sentence)}")
            with st.expander("Technical details", expanded=False):
                st.markdown(technical_details(original))

            keys = edit_keys(i)
            if i in state.editing:
                with st.form(f"edit-form-{qid}-{i}"):
                    st.text_input("Question", key=keys["question"])
                    st.text_input("Correct answer", key=keys["answer"])
                    for n in range(review.N_DISTRACTORS):
                        st.text_input(f"Wrong option {n + 1}", key=keys[f"wrong{n}"])
                    if errors := state.edit_errors.get(i):
                        st.error(
                            "\n".join(f"- {e}" for e in errors),
                            title="This edit cannot be saved",
                        )
                    with st.container(horizontal=True):
                        st.form_submit_button(
                            "Save",
                            type="primary",
                            on_click=save_edit,
                            args=(i, keys, original),
                            key=f"save-{qid}-{i}",
                        )
                        st.form_submit_button(
                            "Cancel", on_click=close_edit, args=(i,), key=f"cancel-{qid}-{i}"
                        )
            else:
                with st.container(horizontal=True, vertical_alignment="center"):
                    st.button(
                        "Edit",
                        icon=":material/edit:",
                        on_click=start_edit,
                        args=(i, keys, mcq),
                        key=f"edit-{qid}-{i}",
                    )
                    if mcq.edited:
                        st.button(
                            "Reset to original",
                            icon=":material/undo:",
                            on_click=reset_edit,
                            args=(i,),
                            key=f"reset-{qid}-{i}",
                        )
                    exclude_key = f"exclude-{qid}-{i}"
                    st.checkbox(
                        "Exclude from export",
                        value=i in state.excluded,
                        key=exclude_key,
                        on_change=set_excluded,
                        args=(i, exclude_key),
                    )

# --- Quiz --------------------------------------------------------------------------------------


def submit_answers() -> None:
    state.submitted = True


def try_again() -> None:
    state.submitted = False
    state.attempt += 1


with quiz_tab:
    questions = {i: m for i, m in enumerate(current.mcqs) if i not in state.excluded}
    if not questions:
        st.info("Every question is excluded; include some in the Review tab to take the quiz.")
    else:

        def answer_key(i: int) -> str:
            return f"answer-{qid}-{state.attempt}-{i}"

        if state.submitted:
            result = webapp.score(
                questions, {i: st.session_state.get(answer_key(i)) for i in questions}
            )
            st.metric("Score", f"{result.correct} / {result.total}")
            if result.unanswered:
                st.caption(f"{result.unanswered} unanswered, counted as wrong.")
            st.button("Try again", on_click=try_again, key="try_again")

        with st.form(f"quiz-{qid}-{state.attempt}"):
            for number, (i, mcq) in enumerate(questions.items(), 1):
                st.radio(
                    f"**Q{number}. {md(mcq.question)}**",
                    options=list(range(len(mcq.options))),
                    format_func=lambda j, o=mcq.options: f"{LETTERS[j]}. {md(o[j])}",
                    index=None,
                    key=answer_key(i),
                    disabled=state.submitted,
                )
                if state.submitted:
                    correct = f"{LETTERS[mcq.correct_index]}. {md(mcq.answer.text)}"
                    if result.right[i]:
                        st.success(f"Right: {correct}", icon=":material/check:")
                    else:
                        st.error(f"Wrong. The answer is {correct}", icon=":material/close:")
                    st.caption(f"Page {mcq.page}: {md(mcq.sentence)}")
            st.form_submit_button(
                "Submit", on_click=submit_answers, disabled=state.submitted, type="primary"
            )

# --- Export ------------------------------------------------------------------------------------

with export_tab:
    kept = webapp.included(current, state.excluded)
    files = webapp.exports(kept) if kept.mcqs else {}
    state.exports = {fmt: file.text for fmt, file in files.items()}
    if not files:
        st.info("Every question is excluded: nothing to export.")
    else:
        excluded_note = f" ({len(state.excluded)} excluded)" if state.excluded else ""
        st.write(f"{len(kept.mcqs)} of {len(quiz.mcqs)} questions will be exported{excluded_note}.")
        for column, (fmt, file) in zip(st.columns(len(files)), files.items(), strict=True):
            column.download_button(
                f"Download {file.label}",
                file.text,
                file_name=file.file_name,
                mime=file.mime,
                key=f"download-{fmt}",
                on_click="ignore",
                width="stretch",
            )
        st.caption(
            "Edited questions are exported as you edited them. JSON holds everything "
            "(answers, distractors, explanations, whether each question was edited, run "
            "settings); CSV one row per question; GIFT imports into Moodle."
        )

# --- Statistics --------------------------------------------------------------------------------

with stats_tab:
    surplus = stats.dropped.get("surplus", 0)
    top = st.columns(4)
    top[0].metric("Pages read", stats.pages)
    top[1].metric("Sentences kept", f"{stats.sentences_kept} / {stats.sentences_total}")
    top[2].metric("Questions accepted", stats.accepted)
    top[3].metric("MCQs", f"{stats.mcqs} / {stats.requested}")

    st.subheader("Pipeline")
    funnel = [
        ("Sentences found", stats.sentences_total),
        ("Sentences a question can be built from", stats.sentences_kept),
        ("Candidate sentences selected", stats.selected),
        ("... with an answer", stats.with_answers),
        ("Questions generated (second chances included)", stats.questions_generated),
        ("Accepted at the first try", stats.accepted_first),
        ("Recovered by a second chance", stats.recovered),
        ("Duplicates removed", stats.duplicates),
        ("Accepted by the quality filter", stats.accepted),
        ("MCQs built", stats.mcqs + surplus),
        ("Surplus (built, not among the best-ranked)", surplus),
        ("MCQs kept", stats.mcqs),
    ]
    st.dataframe(
        {"Step": [s for s, _ in funnel], "Count": [n for _, n in funnel]},
        hide_index=True,
        width="stretch",
    )
    drops = {r: n for r, n in stats.dropped.items() if r != "surplus"}
    if drops:
        st.subheader("Candidates dropped")
        st.dataframe(
            {"Reason": [r.replace("_", " ") for r in drops], "Count": list(drops.values())},
            hide_index=True,
            width="stretch",
        )
    with st.expander("Run details"):
        st.markdown(
            f"- Source: {md(meta.source)}\n"
            f"- Model: {md(meta.qg_model_path)}\n"
            f"- Created: {md(meta.created_at)}\n"
            f"- mcqgen {md(meta.version)}, commit {md((meta.git_commit or 'unknown')[:10])}"
            f"{' (uncommitted changes)' if meta.git_dirty else ''}"
        )

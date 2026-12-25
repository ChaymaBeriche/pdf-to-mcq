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
    attempt    increases with "Try again", so the answer radios start empty
"""

import logging
import string

import streamlit as st

from mcqgen import webapp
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

with review_tab:
    for i, mcq in enumerate(quiz.mcqs):
        with st.container(border=True):
            st.markdown(f"**Q{i + 1}. {md(mcq.question)}**")
            options = []
            for j, option in enumerate(mcq.options):
                text = f"{LETTERS[j]}. {md(option)}"
                if j == mcq.correct_index:
                    options.append(f"- :green[**{text}**] :material/check_circle:")
                else:
                    options.append(f"- {text}")
            st.markdown("\n".join(options))
            st.markdown(f"**Source, page {mcq.page}:** {md(mcq.sentence)}")
            with st.expander("Why this question"):
                rows = webapp.explanation_rows(mcq)
                st.markdown(
                    "| | |\n|---|---|\n"
                    + "\n".join(f"| {md(label)} | {md(value)} |" for label, value in rows)
                )
            st.checkbox("Exclude from export", key=f"exclude-{qid}-{i}")
    state.excluded = {
        i for i in range(len(quiz.mcqs)) if st.session_state.get(f"exclude-{qid}-{i}", False)
    }

# --- Quiz --------------------------------------------------------------------------------------


def submit_answers() -> None:
    state.submitted = True


def try_again() -> None:
    state.submitted = False
    state.attempt += 1


with quiz_tab:
    questions = {i: m for i, m in enumerate(quiz.mcqs) if i not in state.excluded}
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
    kept = webapp.included(quiz, state.excluded)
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
            "JSON holds everything (answers, distractors, explanations, run settings); CSV "
            "one row per question; GIFT imports into Moodle."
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

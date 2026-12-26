# PDF to MCQ

**An offline pipeline that turns PDF documents into multiple-choice questions**, using a fine-tuned T5 for question generation, spaCy for linguistic analysis, an extractive QA model as a quality filter, and embedding-based distractors. It ships with a command-line tool and a Streamlit app, and exports quizzes to JSON, CSV and Moodle GIFT.

[![CI](https://github.com/ChaymaBeriche/pdf-to-mcq/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ChaymaBeriche/pdf-to-mcq/actions/workflows/ci.yml) ![Python 3.11](https://img.shields.io/badge/python-3.11-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green) ![uv](https://img.shields.io/badge/managed%20with-uv-purple)

Built as a course project for an NLP module. Every stage was measured, not just built: the [results](#results) section reports controlled experiments, significance tests, blind human evaluations and their limitations.

---

## Contents

- [What it does](#what-it-does)
- [How it works](#how-it-works)
- [Results](#results)
- [Quick start](#quick-start)
- [Training and evaluation](#training-and-evaluation)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Acknowledgements and licences](#acknowledgements-and-licences)

---

## What it does

Give it a PDF, a number of questions and optionally a page range. It returns a quiz:

```text
Q. What is identified by matching the PDF format and the XML format of the articles in PubMed?
   A) Table regions   ✓
   B) table detection
   C) table snippet
   D) table structure
   Source, page 8
```

*(Generated from a research paper on table recognition.)*

- **Fully offline.** All models run locally once downloaded; nothing is sent anywhere.
- **Teacher in the loop.** The app explains why each question was chosen, flags the questions that need checking, and lets the teacher edit or exclude any question before export.
- **Ready for a real course.** One click exports to Moodle GIFT.

## How it works

```mermaid
flowchart TD
    A[PDF] --> B[Extraction and cleaning<br/>PyMuPDF]
    B --> C[Sentence segmentation<br/>spaCy dependency parse]
    C --> D[Sentence ranking<br/>TF-IDF + embeddings + MMR]
    D --> E[Answer extraction<br/>spaCy NER + noun chunks]
    E --> F[Question generation<br/>fine-tuned T5]
    F --> G[Quality filter<br/>RoBERTa QA answerability]
    G --> H[Distractors<br/>embedding similarity band]
    H --> I[Quiz: CLI, Streamlit, JSON / CSV / GIFT]
    S[(SQuAD v1.1)] -. fine-tuning .-> F
```

| Stage | What it does | Key design choice |
|---|---|---|
| **Extraction** | Reads text by layout blocks; removes repeated headers and footers, page numbers, printer stamps, shredded equations and citation brackets; repairs ligatures and line-break hyphens; detects chapters; stops at the references. | Hyphen repair checks WordNet **and the document's own vocabulary**, because technical terms are missing from general dictionaries. |
| **Segmentation** | Splits blocks into sentences and keeps only those a question can be built from. | A sentence must be a **clause**: its root verb needs a subject in the dependency parse. This removes slide fragments and imperatives that a simple "contains a verb" rule lets through. |
| **Ranking** | Scores sentences by TF-IDF salience and embedding centrality, then selects a diverse set with MMR, shared across chapters in proportion to their size. | IDF is computed over the **whole document** but sentences are ranked **within each chapter**. Words used in only one sentence are ignored, so variables and numbers do not dominate. Sentences about the document itself ("In Section 3, we…") are excluded. |
| **Answer extraction** | Picks the answer span in each sentence. | Named entities plus noun chunks, because course concepts ("gradient descent") are not named entities. Definition subjects are preferred, and answers whose words reappear in the sentence are rejected as leaks. |
| **Question generation** | A T5 model fine-tuned on SQuAD writes a question for the highlighted answer. | The input is a **three-sentence window**, matching the training format; one shared function builds the input for training and inference to avoid training/serving skew. |
| **Quality filter** | Rejects malformed questions, answer leaks, and questions a QA model cannot answer with our answer. | `deepset/roberta-base-squad2` can predict "no answer", so garbled questions fail. Rejected sentences get a second chance with a backup answer. |
| **Distractors** | Chooses three wrong options from the document's own candidates of the same type. | A similarity band (not too far, not too close), MMR for diversity, and checks against synonyms, acronyms of the answer and same-head near-synonyms, which similarity alone cannot detect. |

## Results

All test results use SQuAD v1.1 (official dev set as test set, 10,558 questions common to every condition). Training data was split into train and validation **by Wikipedia article**, so no paragraph appears in both. Full numbers are in [`results/`](results/).

### Question generation

| Model | Training inputs | SacreBLEU | ROUGE-L | METEOR |
|---|---|---:|---:|---:|
| t5-small | full paragraphs | 21.61 | 46.21 | 48.00 |
| t5-small | 3-sentence windows | 21.96 | 46.63 | 48.59 |
| **t5-base** | **3-sentence windows** | **23.18** | **48.34** | **50.90** |

*Evaluated on window inputs, the format the pipeline uses.*

**Context length (controlled experiment).** Training on windows that match real usage beat training on full paragraphs, by a small but significant margin (paired bootstrap, 10,000 samples): ROUGE-L +0.42, 95% CI [+0.18, +0.65]; SacreBLEU +0.35, CI [+0.05, +0.58]. It also halves input length, so training and inference are about twice as fast. Validation scores had suggested the opposite; they were not comparable, because each model was validated on its own input format.

**Model size.** t5-base beats t5-small by a much larger margin: ROUGE-L +1.71, CI [+1.39, +2.04]; SacreBLEU +1.22, CI [+0.91, +1.59]. t5-base also showed the onset of overfitting at epoch 3 (validation loss rising while training loss kept falling); the best checkpoint (epoch 2) is kept automatically.

**Human error analysis (t5-base).** Of the 30 questions with the *lowest* ROUGE-L, 29 were valid questions worded differently from the reference: word-overlap metrics underestimate quality. In a random sample of 30, about 27 were good; the failures were questions targeting the wrong span and questions stating a fact the text does not support. See [`manual_annotation.md`](results/t5-base-window__on__window/manual_annotation.md).

### Quality filter

The custom QA decoding (Transformers 5 removed the question-answering pipeline) was verified against the published reference: EM 78.8 / F1 84.3 on 500 SQuAD questions with full paragraphs, versus 77.9 / 84.0 reported by the model's authors. On known-good, human-written questions with three-sentence windows, the filter would reject about one in five, which is the price of removing wrong and garbled questions.

### Sentence ranking (blind evaluation)

Each method's top-10 sentences were mixed, shuffled and labelled by an annotator who did not know which method chose which sentence.

| Method | Research paper | Lecture slides | Total |
|---|---:|---:|---:|
| TF-IDF only | 7/10 | 10/10 | 17/20 |
| Centrality only | 7/10 | 7/10 | 14/20 |
| **Combined + MMR** | **8/10** | **9/10** | **17/20** |

TF-IDF and centrality selected **no sentence in common** on the paper at equal precision, so they capture complementary signals. The best single method depends on the document; the combination was never the worst, which makes it the safer default. Details: [`ranking_blind_eval.md`](results/ranking_blind_eval.md).

### End to end

On a 10-page research paper, the pipeline produces 10 of 10 requested MCQs in about 20 seconds on an RTX 4060 Laptop GPU (8 GB), models included.

## Quick start

Requirements: Python 3.11, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU for training (inference also runs on CPU, more slowly).

PyTorch is pinned to 2.14.x and its build depends on the platform: the CUDA 12.6 build on Windows, the CPU build on Linux (this is what CI uses), and the standard PyPI build on macOS. To train on Linux with an NVIDIA GPU, point the Linux entry of `[tool.uv.sources]` in `pyproject.toml` at the `pytorch-cu126` index and run `uv lock`.

```bash
git clone https://github.com/ChaymaBeriche/pdf-to-mcq.git
cd pdf-to-mcq
uv sync

# Download every model and dataset once (needs internet), then check offline loading
uv run python scripts/download_assets.py
uv run python scripts/verify_offline.py
```

The fine-tuned T5 is not distributed in this repository (model weights are too large for git). Train it with the commands in the next section; a ready-to-use checkpoint on the Hugging Face Hub is planned.

**Command line**

```bash
uv run mcqgen generate lecture.pdf --n 20 --pages 3-7 --format gift --out quiz.gift
```

Formats: `json`, `csv`, `gift`. Every setting of every stage is in [`configs/pipeline.toml`](configs/pipeline.toml).

**Streamlit app**

```bash
uv run streamlit run app/streamlit_app.py
```

Upload a PDF, choose the number of questions and the model (t5-base for quality, t5-small for speed), then use **Review mode** (explanations, ⚠ badges on questions to check, editing, exclusion) or **Quiz mode** (answer, submit, get a score with the source sentences), and export.

## Training and evaluation

```bash
# 1. Build the training data from SQuAD (window or paragraph inputs)
uv run python training/prepare_data.py --mode window

# 2. Sanity check: the training loop must memorise a few examples
uv run python training/train.py --config configs/t5_small_window.toml --overfit 100

# 3. Fine-tune (each run records its git commit and config in run_info.json)
uv run python training/train.py --config configs/t5_base_window.toml

# 4. Evaluate on the shared test questions, compare, and test significance
uv run python training/evaluate_model.py --model outputs/t5-base-window/final --data data/processed/window --common-ids
uv run python training/compare.py
uv run python training/significance.py --a results/t5-base-window__on__window --b results/t5-small-window__on__window
```

Training uses bf16 (T5 is unstable in fp16). t5-small trains in about 20 minutes and t5-base in about an hour on an 8 GB laptop GPU.

## Project structure

```text
src/mcqgen/          the package: one module per pipeline stage
  extraction.py      PDF text and layout cleaning
  segmentation.py    sentence splitting and clause filtering
  ranking.py         TF-IDF, centrality, MMR, allocation across chapters
  answers.py         answer candidates, scoring, leak checks, distractor pool
  qg.py              T5 question generation (shared by training and app)
  qg_format.py       the model input format (shared by training and app)
  filtering.py       question checks and QA answerability
  distractors.py     distractor selection and safety checks
  pipeline.py        end-to-end orchestration
  cli.py, webapp.py  command line and app logic
app/                 Streamlit interface
training/            data preparation, fine-tuning, evaluation, analysis
scripts/             asset download, offline checks, stage inspection
configs/             pipeline and training configurations
results/             evaluation metrics, comparisons, annotations
tests/               unit and end-to-end tests (no GPU or real data needed)
```

Development: `uv run pytest -m "not models"` runs the fast suite (what CI runs on every push and pull request, with no GPU and no model downloads). `uv run pytest -m models` runs the end-to-end smoke test with the real models; it needs the fine-tuned model in `outputs/`. Linting: `uv run ruff check .` and `uv run ruff format --check .`.

## Limitations

- **Prose works much better than slides.** Slide fragments and formulas rarely contain full statements of fact; this showed up consistently at every stage.
- **English only**, because the models are trained on English data.
- **Distractors are the weakest stage.** The checks remove distractors that are also correct, but cannot ensure a distractor is the same *kind* of thing as the answer (a model offered as a dataset). This needs fine-grained typing and is an open problem.
- **The QA filter checks consistency, not usefulness.** A trivial question that the text answers passes; usefulness depends on the earlier stages.
- **The filter rejects about 20% of good questions**, a deliberate trade-off.
- **Text-based PDFs only**; scanned pages are detected but not OCR'd.
- **Small-scale human evaluations** (one annotator, a few documents) and **one training seed** per model: differences are indicative unless a significance test is reported.
- Smaller known issues: removing citation brackets can leave a gap in a sentence; pronouns are not resolved; inconsistent spellings in a source can defeat hyphen repair.

## Acknowledgements and licences

Code: [MIT](LICENSE) © 2026 Chayma Beriche.

This project builds on:

- **SQuAD v1.1** (Rajpurkar et al., 2016), licensed CC BY-SA 4.0. Some files in `results/` quote SQuAD passages and are shared under the same licence.
- **T5** (Raffel et al., 2020), `google-t5/t5-small` and `google-t5/t5-base`.
- **`deepset/roberta-base-squad2`** for the answerability filter.
- **`sentence-transformers/all-MiniLM-L6-v2`** for embeddings.
- **spaCy** with `en_core_web_lg`, **NLTK** with WordNet, **PyMuPDF**, **Hugging Face Transformers**, **PyTorch** and **Streamlit**.

Each model and dataset keeps its own licence; check them before redistributing.

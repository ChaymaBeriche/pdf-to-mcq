# Manual annotation: t5-base-window on window test inputs

Companion to `error_analysis.md` in this folder. Annotated by hand on 2026-12-24 by one annotator (the project author).

## Method

Each generated question was read with its source window and highlighted answer, and judged with one test:
"If a student read only the text and the generated question, would the highlighted answer be the single correct answer?"

Labels:

- **A. Good:** the highlighted answer is the correct answer to the generated question.
- **B. Wrong target:** a well-formed question whose answer is something else in the text.
- **C. Too vague:** several different answers could be correct.
- **D. Wrong fact:** the question states something the text does not say.

Two samples were annotated: the 30 examples with the lowest sentence-level ROUGE-L, and 30 random examples (seed 42), as listed in `error_analysis.md`.

## Results

| Sample | A. Good | B. Wrong target | C. Too vague | D. Wrong fact |
|---|---:|---:|---:|---:|
| 30 lowest ROUGE-L | 29 | 1 | 0 | 0 |
| 30 random | 27 (26 with second opinion) | 1 | 0 (1 with second opinion) | 2 |

## Findings

1. **Word-overlap metrics underestimate quality.** 29 of the 30 lowest-scoring questions, many with ROUGE-L 0, are valid questions for the highlighted answer. They are worded differently from the human reference, not wrong.
2. **About 1 question in 10 is genuinely flawed** in the random sample (3 of 30, or 4 with the second opinion).
3. **Wrong-fact questions are the most harmful error for a quiz tool,** because a false premise teaches the student something incorrect. This motivates the answerability filter planned for the pipeline: an extractive QA model answers each generated question from the text, and the question is discarded if its answer differs from the highlighted one. The wrong-target and wrong-fact cases found here are the kind of error that filter is designed to catch.
4. **The automatic signals are only hints.** `wh_mismatch` fires on 26.1% of predictions, but most of these (for example what -> where) are harmless rewordings.

## Limitations

- Small samples (30 + 30 questions).
- One annotator. A second reviewer disagreed on one random example (#3), labelling it C instead of A. Labels from two independent annotators, with an agreement measure such as Cohen's kappa, would make these numbers more reliable.

## Labels: 30 lowest ROUGE-L

| # | Question id | ROUGE-L | Label | Note |
|---:|---|---:|---|---|
| 1 | 56be4db0acb8001400a502ef | 0.00 | A (Good) |  |
| 2 | 56beace93aeaaa14008c91e0 | 0.00 | A (Good) |  |
| 3 | 56beace93aeaaa14008c91e1 | 0.00 | A (Good) |  |
| 4 | 56bebde53aeaaa14008c9338 | 0.00 | A (Good) |  |
| 5 | 56bec8a13aeaaa14008c9436 | 0.00 | A (Good) |  |
| 6 | 56bf10f43aeaaa14008c94fe | 0.00 | A (Good) |  |
| 7 | 56bf10f43aeaaa14008c94ff | 0.00 | A (Good) |  |
| 8 | 56d600e31c85041400946eb0 | 0.00 | A (Good) |  |
| 9 | 56d6ee6e0d65d21400198257 | 0.00 | A (Good) |  |
| 10 | 56de15104396321400ee25b7 | 0.00 | A (Good) |  |
| 11 | 56de40da4396321400ee270a | 0.00 | A (Good) |  |
| 12 | 56e057e1231d4119001ac044 | 0.00 | A (Good) |  |
| 13 | 56e0812c231d4119001ac214 | 0.00 | A (Good) |  |
| 14 | 56e10296cd28a01900c67425 | 0.00 | A (Good) |  |
| 15 | 56e1c3e1e3433e1400423149 | 0.00 | A (Good) |  |
| 16 | 56e202e9e3433e1400423244 | 0.00 | A (Good) |  |
| 17 | 56e74e4800c9c71400d76f79 | 0.00 | A (Good) |  |
| 18 | 56e759bb00c9c71400d77002 | 0.00 | A (Good) |  |
| 19 | 56e75f5500c9c71400d7703e | 0.00 | A (Good) |  |
| 20 | 56e768ce37bdd419002c3f67 | 0.00 | A (Good) |  |
| 21 | 56e775ec00c9c71400d7715c | 0.00 | A (Good) |  |
| 22 | 56e77b8c00c9c71400d77196 | 0.00 | A (Good) |  |
| 23 | 56f8046faef2371900625d71 | 0.00 | A (Good) |  |
| 24 | 56f8541da6d7ea1400e17577 | 0.00 | A (Good) |  |
| 25 | 56f8575aaef2371900625ffe | 0.00 | A (Good) |  |
| 26 | 56f86b44a6d7ea1400e175f9 | 0.00 | B (Wrong target) | Answer "Faith alone"; question asks who would speak about cutting away works. Also repeats "clearly". |
| 27 | 56f881e3a6d7ea1400e176f5 | 0.00 | A (Good) |  |
| 28 | 56f897059b226e1400dd0c61 | 0.00 | A (Good) |  |
| 29 | 56f8a2969e9bad19000a022e | 0.00 | A (Good) |  |
| 30 | 56f8bd509b226e1400dd0ef0 | 0.00 | A (Good) |  |

## Labels: 30 random examples (seed 42)

| # | Question id | ROUGE-L | Label | Note |
|---:|---|---:|---|---|
| 1 | 5737898f1c45671900574499 | 26.09 | A (Good) |  |
| 2 | 56e1ddfce3433e14004231d8 | 50.00 | A (Good) |  |
| 3 | 56bf48cc3aeaaa14008c95af | 35.29 | A (Good) | Second reviewer would label C: "What color are the Broncos' jerseys?" is only answered by "white" for the road jerseys in that game. |
| 4 | 5726400589a1e219009ac5f2 | 42.86 | A (Good) |  |
| 5 | 5725e44238643c19005ace36 | 35.71 | D (Wrong fact) | Says Surveyor 3 landed on the Apollo 12 mission; the text says it landed in April 1967. |
| 6 | 571ccfbadd7acb1400e4c164 | 30.00 | A (Good) |  |
| 7 | 56f827caa6d7ea1400e1743a | 50.00 | A (Good) |  |
| 8 | 56e127bccd28a01900c6765f | 26.67 | D (Wrong fact) | Reverses who congratulated whom: the 70 pioneers, including Einstein, sent the letters. |
| 9 | 572976cfaf94a219006aa495 | 26.67 | A (Good) |  |
| 10 | 56e0f32d231d4119001ac4cb | 16.00 | A (Good) |  |
| 11 | 5730035e04bcaa1900d77003 | 100.00 | A (Good) |  |
| 12 | 57273d8bf1498d1400e8f500 | 100.00 | A (Good) |  |
| 13 | 56d71d150d65d2140019836f | 35.71 | A (Good) |  |
| 14 | 56bebde53aeaaa14008c9338 | 0.00 | A (Good) |  |
| 15 | 56e10b6ee3433e1400422b25 | 9.52 | A (Good) |  |
| 16 | 571c91c8dd7acb1400e4c10e | 36.36 | A (Good) |  |
| 17 | 57265bdfdd62a815002e82a0 | 32.00 | A (Good) |  |
| 18 | 5728809f2ca10214002da40f | 33.33 | A (Good) |  |
| 19 | 573092088ab72b1400f9c598 | 26.09 | A (Good) |  |
| 20 | 56bebbbf3aeaaa14008c9317 | 90.91 | A (Good) |  |
| 21 | 572fe92204bcaa1900d76e96 | 33.33 | B (Wrong target) | Answer "Lindau"; question asks where the northern shore is. |
| 22 | 57112686b654c5140001fbd7 | 71.43 | A (Good) |  |
| 23 | 572976791d046914007794af | 38.10 | A (Good) |  |
| 24 | 5728eef92ca10214002daab2 | 8.33 | A (Good) |  |
| 25 | 571cb010dd7acb1400e4c12c | 33.33 | A (Good) |  |
| 26 | 5727ec062ca10214002d99b8 | 19.05 | A (Good) |  |
| 27 | 572fffb1b2c2fd14005686fa | 35.71 | A (Good) |  |
| 28 | 572648e8dd62a815002e8079 | 50.00 | A (Good) |  |
| 29 | 56be53b8acb8001400a50314 | 70.59 | A (Good) |  |
| 30 | 56f8cc399e9bad19000a0515 | 21.05 | A (Good) |  |

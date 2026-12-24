# Ranking ablation: blind evaluation

Date: 2026-12-24. Document: sample 3 (a two-column research paper, 236 kept sentences, one section).
The source document is copyrighted and not included in this repository, so only scores are reported here.

## Method

- Ranking methods compared, each taking its top 10 sentences of the section:
  1. TF-IDF salience only (IDF over all sentences of the document, lemmas appearing in at least 2 sentences, at least 3 characters, numbers excluded; salience = mean weight of content words)
  2. Embedding centrality only (all-MiniLM-L6-v2, cosine similarity to the section centroid)
  3. Combined relevance (min-max normalised, w = 0.5) with MMR selection (lambda = 0.7)
- The union of the three top-10 lists (24 distinct sentences) was shuffled (seed 42) and labelled by one annotator without knowing which method selected which sentence.
- Label G: the sentence states an important idea, method or result that a student of the paper should be able to answer a question about. Label J: junk, a minor detail, or a sentence about the paper's structure ("In Section 3, we introduce...").
- Metric: precision@10, the number of G sentences among each method's top 10.

## Results

| Method | G in top 10 | precision@10 |
|---|---:|---:|
| TF-IDF only | 7 | 0.70 |
| Centrality only | 7 | 0.70 |
| Combined + MMR | 8 | 0.80 |

Overlap between the top-10 lists:

| Pair | Shared sentences |
|---|---:|
| TF-IDF & centrality | 0 |
| TF-IDF & combined + MMR | 5 |
| Centrality & combined + MMR | 1 |

## Interpretation

- TF-IDF and centrality reach the same precision with no sentence in common: they capture different, complementary signals.
- The combined ranking scored highest, but the margin is one sentence out of ten, on one document with one annotator. This is weak evidence, not a significant difference.
- With w = 0.5 the combined list shares 5 sentences with TF-IDF and only 1 with centrality, so TF-IDF currently dominates the combination.

## Second evaluation: lecture slides (added later on 2026-12-24)

Document: sample 1 (lecture slides), section "Chapter 6: Dimensionality reduction" (26 kept sentences). The union of the three top-10 lists had 17 distinct sentences.

This evaluation was run after two rules were added to the ranking: a meta-discourse filter (sentences about the document itself, such as "In Section 3, we introduce...", are never selected) and a pronoun-subject penalty (relevance halved when the subject is a pronoun such as "it"). Both rules were designed by looking at the sample 3 sheet, so they were evaluated on a different document. They barely fire on slides (0 meta-discourse sentences and 2 pronoun subjects in the whole deck), so this sheet mainly tests how the ranking methods generalise to slides, not the new rules.

| Method | G in top 10 | precision@10 |
|---|---:|---:|
| TF-IDF only | 10 | 1.00 |
| Centrality only | 7 | 0.70 |
| Combined + MMR | 9 | 0.90 |

| Pair | Shared sentences |
|---|---:|
| TF-IDF & centrality | 4 |
| TF-IDF & combined + MMR | 7 |
| Centrality & combined + MMR | 6 |

The overlap is higher than on the paper because the section is small: each top 10 covers more than a third of its 26 kept sentences.

## Both evaluations together

| Method | Paper (sample 3) | Slides (sample 1, ch. 6) | Total G |
|---|---:|---:|---:|
| TF-IDF only | 7/10 | 10/10 | 17/20 |
| Centrality only | 7/10 | 7/10 | 14/20 |
| Combined + MMR | 8/10 | 9/10 | 17/20 |

- The best single method depends on the document: TF-IDF and centrality tied on the paper, while TF-IDF clearly won on the slides.
- The combined ranking was never the worst method and tied for the best total. Because the best single method changes with the document, a combination that is never far from the best is the safer default. This is why the pipeline uses combined + MMR.
- These are small samples (20 judgements per method, one annotator), so the differences are indicative, not statistically significant.

## Limitations

- Two documents, one section each, one annotator, k = 10.
- The meta-discourse filter has not yet been evaluated on a document that was not used to design it. A fresh research paper is needed for that.
- A larger evaluation (more documents and sections, a second annotator) is needed before drawing firm conclusions.

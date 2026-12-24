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

## Limitations

- One document, one section, one annotator, k = 10.
- A larger evaluation (several documents and sections, a second annotator) is needed before drawing firm conclusions.

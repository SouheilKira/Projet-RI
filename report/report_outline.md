# LAB 5 report outline: evaluation of IR systems on MEDLINE

Target: about 18 pages (the assignment asks for 10 to 20). Each section lists
what to write, the formulas, the figures to insert and the measured results.
Paths are relative to the project folder. The tables were generated from
`results/`.

## 0. Cover page and contributions (1 page)

The assignment requires this at the **start** of the report. Only the group knows
who did what, so the name column is for you to complete.

| Part | Contributor(s) |
|---|---|
| Group leader, coordination | |
| Data loading, preprocessing, indexing | |
| Vector Space and LSI | |
| BIR, Extended BIR, BM25 | |
| Language models | |
| Evaluation metrics and experiments | |
| User interface | |
| Learning to Rank | |
| Tests | |
| Report | |

## 1. Introduction (0.5 page)

* Goal: compare the retrieval systems of Labs 1 to 4 with the standard metrics
  on a real collection, and identify the most effective one.
* Scope: 11 models, one shared preprocessing pipeline, plus the Learning to Rank
  bonus.
* Report plan.

## 2. Experimental setup (0.75 page)

* Python 3.10; NumPy, SciPy, pandas, scikit-learn, NLTK, Matplotlib, Streamlit
  (exact versions: `requirements-lock.txt`).
* Parameters: LSI k = 100; BM25 k1 = 1.2, b = 0.75; Jelinek-Mercer lambda = 0.2;
  Dirichlet mu = 0.3 × average document length = 27.94.
* Evaluation cut-offs: P, R, F1 on the top 20; P@5, P@10; DCG@20, nDCG@20.
* Reproducibility: one command (`python run_experiments.py`), fixed seeds,
  checksums of the data recorded in `results/run_config.json`.
* Verification: 97 automated tests. On the lab collection D1 to D6, with each
  lab's own tokenizer and parameters, the models give the same numbers as the
  Lab 1 to 4 scripts. The metrics are checked against hand-computed examples and
  against scikit-learn.

## 3. Dataset (0.75 page)

| Property | Value |
|---|---:|
| Documents (MED.ALL) | 1,033 |
| Queries (MED.QRY) | 30 |
| Relevance judgments (MED.REL) | 696 |
| Relevant documents per query: min / mean / max | 9 / 23.2 / 39 |
| Index terms | 9,996 |
| Postings (term-document pairs) | 65,747 |
| Tokens after preprocessing | 96,191 |
| Average document length (terms) | 93.1 |

* Describe the file formats: `.I` (identifier), `.W` (text); MED.REL lines are
  `query 0 document relevance`.
* State where the files came from (`data/SOURCE.md`).
* Example: query I1, "the crystalline lens in vertebrates, including humans.",
  has 37 relevant documents.

## 4. Preprocessing and indexing (1 page)

1. Tokenization with the regular expression of the lab sheets:
   `(?:[A-Za-z]\.)+|[A-Za-z]+[\-@]\d+(?:\.\d+)?|\d+(?:[\.\,\-]\d+)*%?|[A-Za-z]+`
2. Removal of the NLTK English stop words (198).
3. Porter stemming.
4. Weighting (Lab 1): `w(t,d) = freq(t,d) / max_freq(d) × log10(1 + N / n_t)`.
5. Structures: document-term matrix (sparse) and inverted index
   `term -> {document: (frequency, weight)}`.

* The same pipeline processes documents and queries, for every model.
* Worked example: query I1 becomes `crystallin, len, vertebr, includ, human`.
* Tokenizer check: the group's `lab1.py` uses a different expression. MAP changes
  by about 0.002 or less for every model (`results/tokenizer_sensitivity.csv`).

## 5. Retrieval models (3 pages)

Notation: N documents; n_t documents containing t; f(t,d) frequency; N_d length
of d; N_avg average length; |V| vocabulary size; cf(t) frequency in the
collection; N_C tokens in the collection.

**5.1 Vector Space Model.** Documents are TF-IDF vectors, the query is binary:
`cos(q,d) = Σ_{t∈q} w(t,d) / (‖d‖ √|q|)`.

**5.2 LSI.** Singular value decomposition of the term-document TF-IDF matrix,
`W = U S Vᵀ`, truncated to k = 100. Query projection `q_k = qᵀ U_k S_k⁻¹`;
score `cos(q_k, V_k[d])`.

**5.3 Classic BIR.** Presence or absence of terms only.
`c_t = log10( p_t (1 − q_t) / (q_t (1 − p_t)) )`, `RSV(q,d) = Σ_{t∈q∩d} c_t`.

* Without relevance data: `p_t = 0.5`, `q_t = (n_t + 0.5)/(N + 1)`.
* With relevance data: `p_t = (r_t + 0.5)/(R + 1)`,
  `q_t = (n_t − r_t + 0.5)/(N − R + 1)`, where R is the number of relevant
  documents of the query and r_t the number of them containing t.

**5.4 Extended BIR.** Same c_t, TF-IDF document weights:
`RSV(q,d) = Σ_{t∈q} c_t · w(t,d)`. With and without relevance data.

**5.5 BM25.** `idf_t = log10((N − n_t + 0.5)/(n_t + 0.5))`;
`RSV = Σ_{t∈q} idf_t · f (k1+1) / (f + k1 (1 − b + b N_d/N_avg))`.

**5.6 Language models.** Query likelihood, in the log domain to avoid underflow:
`log P(q|d) = Σ_{t∈q} log P(t|d)`.

| Model | P(t\|d) |
|---|---|
| MLE | f(t,d) / N_d |
| Add-1 | (f(t,d) + 1) / (N_d + \|V\|) |
| Jelinek-Mercer, λ = 0.2 | (1 − λ) f(t,d)/N_d + λ cf(t)/N_C |
| Dirichlet, μ = 27.94 | (f(t,d) + μ cf(t)/N_C) / (N_d + μ) |

Zero cases: a query word absent from the whole collection is ignored; under MLE a
document missing any query term has probability 0 and is not retrieved.

## 6. Evaluation methodology (1.5 pages)

Define each metric, with a small hand-computed example. Suggested example:
ranking `a, x, b, y, c`, relevant set `{a, b, c, d}`.

| Metric | Definition | Value on the example |
|---|---|---|
| Precision | relevant retrieved / retrieved | 3/5 = 0.600 |
| Recall | relevant retrieved / relevant | 3/4 = 0.750 |
| F1 | 2PR/(P+R) | 0.667 |
| P@5 | relevant in top 5 / 5 | 0.600 |
| R-Precision (R = 4) | relevant in top R / R | 2/4 = 0.500 |
| RR | 1 / rank of first relevant | 1.000 |
| AP | mean over relevant of precision at their rank | (1 + 2/3 + 3/5)/4 = 0.567 |
| Interpolated AP (11 points) | mean of max precision at recall ≥ level | (3×1 + 3×0.667 + 2×0.6)/11 = 0.564 |
| DCG@20 | Σ rel_i / log2(i+1) | 1 + 0.5 + 0.387 = 1.887 |
| nDCG@20 | DCG / ideal DCG | 1.887 / 2.562 = 0.737 |

* MAP, Interpolated MAP and MRR are the means over the 30 queries.
* Averages are macro-averages: every query has the same weight.
* **Gain (%)** = (nDCG_model − nDCG_baseline) / nDCG_baseline × 100, with mean
  nDCG@20 over queries I1 to I10. The assignment names no baseline; the Vector
  Space Model (model 1) is used.
* Significance: paired t-test and Wilcoxon signed-rank test on the 30 AP values.
* Ties: equal scores are ordered by a fixed random permutation.

## 7. Results (3 pages)

### Table 1: set-based and cut-off metrics
| Model | P@20 | R@20 | F1@20 | P@5 | P@10 | R-Prec |
|---|---:|---:|---:|---:|---:|---:|
| VSM | 0.532 | 0.490 | 0.491 | 0.727 | 0.633 | 0.512 |
| LSI | 0.630 | 0.572 | 0.579 | 0.840 | 0.767 | 0.622 |
| BIR | 0.475 | 0.435 | 0.438 | 0.693 | 0.607 | 0.457 |
| BIR + rel. | 0.647 | 0.595 | 0.598 | 0.840 | 0.757 | 0.619 |
| Ext. BIR | 0.542 | 0.502 | 0.502 | 0.613 | 0.630 | 0.533 |
| Ext. BIR + rel. | 0.633 | 0.577 | 0.583 | 0.793 | 0.740 | 0.615 |
| BM25 | 0.545 | 0.505 | 0.505 | 0.747 | 0.670 | 0.522 |
| LM MLE | 0.096 | 0.015 | 0.023 | 0.053 | 0.040 | 0.015 |
| LM Add-1 | 0.468 | 0.441 | 0.438 | 0.660 | 0.583 | 0.449 |
| LM JM | 0.500 | 0.470 | 0.467 | 0.747 | 0.620 | 0.477 |
| LM Dirichlet | 0.472 | 0.443 | 0.440 | 0.693 | 0.587 | 0.445 |
| LTR (RF) | 0.633 | 0.575 | 0.582 | 0.800 | 0.757 | 0.621 |

### Table 2: ranking metrics
| Model | MAP | Interp. MAP | MRR | DCG@20 | nDCG@20 |
|---|---:|---:|---:|---:|---:|
| VSM | 0.515 | 0.531 | 0.944 | 4.218 | 0.646 |
| LSI | 0.645 | 0.651 | 0.928 | 4.848 | 0.735 |
| BIR | 0.475 | 0.493 | 0.809 | 3.765 | 0.574 |
| BIR + rel. | 0.645 | 0.651 | 0.908 | 4.903 | 0.746 |
| Ext. BIR | 0.509 | 0.529 | 0.791 | 4.033 | 0.619 |
| Ext. BIR + rel. | 0.624 | 0.636 | 0.917 | 4.790 | 0.730 |
| BM25 | 0.540 | 0.550 | 0.908 | 4.281 | 0.656 |
| LM MLE | 0.014 | 0.017 | 0.100 | 0.263 | 0.037 |
| LM Add-1 | 0.453 | 0.465 | 0.847 | 3.736 | 0.573 |
| LM JM | 0.501 | 0.507 | 0.897 | 4.007 | 0.615 |
| LM Dirichlet | 0.447 | 0.458 | 0.891 | 3.820 | 0.587 |
| LTR (RF) | 0.644 | 0.650 | 0.892 | 4.779 | 0.727 |

### Table 3: gain on queries I1 to I10
| Model | Mean nDCG@20, I1-I10 | Gain over VSM (%) |
|---|---:|---:|
| VSM | 0.657 | +0.0 |
| LSI | 0.757 | +15.2 |
| BIR | 0.556 | -15.4 |
| BIR + rel. | 0.693 | +5.4 |
| Ext. BIR | 0.585 | -11.0 |
| Ext. BIR + rel. | 0.695 | +5.7 |
| BM25 | 0.643 | -2.2 |
| LM MLE | 0.014 | -97.8 |
| LM Add-1 | 0.621 | -5.4 |
| LM JM | 0.631 | -3.9 |
| LM Dirichlet | 0.609 | -7.3 |
| LTR (RF) | 0.710 | +8.1 |

### Table 4: significance against LSI, the best model without judgments
| Model vs LSI | MAP difference | Better / worse queries | t-test p | Wilcoxon p |
|---|---:|---:|---:|---:|
| VSM | -0.130 | 7 / 23 | <0.001 | <0.001 |
| BIR | -0.170 | 6 / 24 | <0.001 | <0.001 |
| BIR + rel. | -0.001 | 15 / 15 | 0.98 | 0.76 |
| Ext. BIR | -0.136 | 5 / 25 | <0.001 | <0.001 |
| Ext. BIR + rel. | -0.021 | 16 / 14 | 0.48 | 0.86 |
| BM25 | -0.105 | 10 / 20 | <0.001 | <0.001 |
| LM MLE | -0.631 | 0 / 30 | <0.001 | <0.001 |
| LM Add-1 | -0.192 | 4 / 26 | <0.001 | <0.001 |
| LM JM | -0.144 | 6 / 24 | <0.001 | <0.001 |
| LM Dirichlet | -0.198 | 5 / 25 | <0.001 | <0.001 |
| LTR (RF) | -0.001 | 15 / 15 | 0.91 | 0.92 |

### Figures

1. `report/figures/pr_curves.png`: precision-recall curves.
2. `report/figures/pr_interpolated.png`: interpolated precision-recall curves.
3. `report/figures/map.png` and `map_interpolated.png`.
4. `report/figures/ndcg20.png`, `precision_at_k.png`, `rr_rprecision.png`.
5. `report/figures/precision_recall_f1.png`, `gain.png`.

In every caption, say that the two "+ rel." models use the judgments of the query
being evaluated.

## 8. Comparative analysis (2 pages)

**The best model depends on the metric.** BIR with relevance leads on P@20, R@20,
F1, interpolated MAP and nDCG@20; LSI leads on MAP, P@10 and R-Precision (and ties
on P@5); VSM leads on MRR (0.944), so it most reliably puts a relevant document
first.

**Without judgments, LSI is the most effective.** MAP 0.645 against 0.540 for
BM25, 20 queries better and 10 worse (p < 0.001). Among the nine models that use
no judgment, LSI has the best AP on 19 of the 30 queries.

**Why LSI helps here: vocabulary mismatch.** 67 of the 696 relevant documents
(9.6%) share no index term with their query, so term-matching models cannot
distinguish them from other non-matching documents. Query I10, "neoplasm
immunology", is the clearest case: 15 of its 24 relevant documents contain
neither term; AP is 0.684 with LSI and 0.243 with BM25.

**LSI is not better everywhere.** BM25 wins on I30 (0.381 against 0.242), I25
(0.810 against 0.695) and I27 (0.676 against 0.573). Open these in the *Query
analysis* page and comment on the documents each model ranks first.

**Probabilistic models.**

* BIR (0.475) uses neither term frequency nor document length.
* TF-IDF weights raise it to 0.509 (Extended BIR), but the gain is not
  significant (15 queries better, 15 worse).
* BM25, with saturated frequency and length normalisation, reaches 0.540. It is
  above VSM (0.515; 20 queries better, 10 worse) but not significantly (p ≈ 0.1),
  and 2.2% below it on nDCG@20 for I1 to I10.
* Relevance data raise BIR to 0.645 and Extended BIR to 0.624. The weights come
  from the judgments of the evaluated query, so this shows what good term weights
  could achieve and is not a fair win over the other models. The difference
  between the two "+ rel." models is not significant.

**Language models.**

* MLE (0.014) requires every query term in a document: it returns documents for
  only 3 queries (I10, I19, I23), 18 documents in all, 16 of them relevant.
* Add-1 (0.453): the vocabulary (9,996) is far larger than a document (93 terms
  on average), so pseudo-counts make up about 99% of the smoothed denominator and
  flatten the differences between documents.
* Jelinek-Mercer (0.501) is significantly better than Add-1 (23 queries better, 7
  worse) and than Dirichlet (0.447; 25 better, 5 worse). Add-1 and Dirichlet do
  not differ significantly. BM25 is significantly better than Jelinek-Mercer.

**Final ranking.** Give it separately for models without judgments (LSI, BM25,
VSM, Extended BIR, Jelinek-Mercer, BIR, Add-1, Dirichlet, MLE, by MAP) and for the
two relevance-feedback models.

## 9. Learning to Rank, bonus (1.5 pages)

* **Approach:** pointwise regression with a Random Forest: each (query, document)
  pair is an example labelled 1 if relevant, else 0; documents are ranked by the
  predicted value.
* **Why a Random Forest:** it handles features on different scales and non-linear
  interactions with little tuning.
* **Settings:** 300 trees, `min_samples_leaf` = 5, `max_features` = sqrt, seed 42,
  fixed before evaluation.
* **Features (24):** TF-IDF sum, VSM cosine, BM25, LSI cosine, Jelinek-Mercer,
  Dirichlet, Add-1, BIR, Extended BIR (no relevance data); the same nine scaled
  to [0, 1] within each query; overlap count, overlap ratio, matched IDF, query
  term frequency, document length, query length.
* **No leakage:** 5-fold cross-validation by query; a query is ranked by a forest
  trained on the other folds only; features never receive judgments; no tuning on
  test folds.

**Results** (Tables 1 to 4 include LTR):

* MAP 0.644 against 0.645 for LSI: no significant difference (15 queries better,
  15 worse).
* Clearly better than BM25: MAP +0.104, 25 queries better, 5 worse (p < 0.001).
* Lower than LSI on P@5 (0.800 against 0.840) and on nDCG@20 (0.727 against
  0.735).

### Table 5: most important features
| Feature | Mean importance |
|---|---:|
| lsi_cosine | 0.182 |
| lsi_cosine_scaled | 0.180 |
| extended_bir | 0.064 |
| vsm_cosine | 0.060 |
| bm25_scaled | 0.052 |
| extended_bir_scaled | 0.050 |
| bm25 | 0.048 |
| vsm_cosine_scaled | 0.043 |

**Discussion.** The two LSI features carry about 36% of the importance, so the
forest relies mainly on the strongest single signal and does not improve on it.
Impurity importance splits credit between correlated features, so read it as
indicative. With only 30 queries there is little to learn from; whether more
training data would change the result was not tested.

Figures: `report/figures/ltr_feature_importance.png`,
`report/screenshots/6_learning_to_rank.png`.

## 10. User interface (2 pages)

Run with `python -m streamlit run app.py`. One short paragraph per screenshot
(query I1, as the assignment suggests):

1. `report/screenshots/1_dashboard.png`: collection statistics, models, MAP.
2. `report/screenshots/2_query_explorer_I1.png`: ranked results, scores,
   relevance, document text.
3. `report/screenshots/3_model_comparison.png`: all metrics, best values
   highlighted.
4. `report/screenshots/4_visualizations.png`: precision-recall curves.
5. `report/screenshots/5_query_analysis_I1.png`: where each model ranks the
   relevant documents.

## 11. Limitations and conclusion (1 page)

* One collection, 30 queries, binary relevance.
* Relevance-feedback models are evaluated with the judgments they learned from.
* Parameters are those of the assignment; they were not tuned.
* Several comparisons were made without correction. Every difference from LSI
  reported as significant has p < 0.001, so it stays significant under a
  Bonferroni threshold (0.05/11).
* The tokenizer and the DCG discount are choices; their effect is documented in
  `results/`.

**Conclusion.** Answer the assignment's question: among the systems of the labs,
used without relevance judgments, LSI (k = 100) performs best on MEDLINE (MAP
0.645, nDCG@20 0.735), followed by BM25 (0.540, 0.656). The Learning to Rank model
matches LSI but does not exceed it.

## Appendix: average precision of every query

| Query | VSM | LSI | BIR | BIR + rel. | Ext. BIR | Ext. BIR + rel. | BM25 | LM MLE | LM Add-1 | LM JM | LM Dirichlet | LTR (RF) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| I1 | 0.82 | 0.93 | 0.72 | 0.95 | 0.81 | 0.99 | 0.82 | 0.00 | 0.75 | 0.73 | 0.61 | 0.95 |
| I2 | 0.40 | 0.60 | 0.44 | 0.59 | 0.37 | 0.47 | 0.50 | 0.00 | 0.50 | 0.46 | 0.33 | 0.54 |
| I3 | 0.56 | 0.76 | 0.58 | 0.60 | 0.52 | 0.52 | 0.58 | 0.00 | 0.59 | 0.58 | 0.57 | 0.66 |
| I4 | 0.43 | 0.57 | 0.36 | 0.56 | 0.23 | 0.45 | 0.38 | 0.00 | 0.44 | 0.43 | 0.41 | 0.41 |
| I5 | 0.72 | 0.86 | 0.65 | 0.82 | 0.64 | 0.79 | 0.76 | 0.00 | 0.69 | 0.79 | 0.75 | 0.89 |
| I6 | 0.78 | 0.73 | 0.65 | 0.68 | 0.71 | 0.76 | 0.77 | 0.00 | 0.68 | 0.77 | 0.78 | 0.79 |
| I7 | 0.55 | 0.60 | 0.61 | 0.66 | 0.59 | 0.62 | 0.62 | 0.00 | 0.55 | 0.58 | 0.49 | 0.59 |
| I8 | 0.52 | 0.38 | 0.16 | 0.29 | 0.55 | 0.51 | 0.39 | 0.00 | 0.29 | 0.37 | 0.33 | 0.39 |
| I9 | 0.43 | 0.68 | 0.37 | 0.79 | 0.40 | 0.72 | 0.46 | 0.00 | 0.30 | 0.37 | 0.35 | 0.67 |
| I10 | 0.26 | 0.68 | 0.17 | 0.23 | 0.23 | 0.24 | 0.24 | 0.04 | 0.25 | 0.22 | 0.20 | 0.57 |
| I11 | 0.47 | 0.85 | 0.51 | 0.69 | 0.44 | 0.52 | 0.59 | 0.00 | 0.45 | 0.56 | 0.48 | 0.79 |
| I12 | 0.45 | 0.58 | 0.61 | 0.69 | 0.49 | 0.57 | 0.64 | 0.00 | 0.48 | 0.63 | 0.63 | 0.62 |
| I13 | 0.88 | 0.84 | 0.85 | 0.85 | 0.83 | 0.86 | 0.89 | 0.00 | 0.85 | 0.89 | 0.87 | 0.88 |
| I14 | 0.64 | 0.79 | 0.70 | 0.90 | 0.78 | 0.90 | 0.73 | 0.00 | 0.53 | 0.56 | 0.34 | 0.84 |
| I15 | 0.46 | 0.72 | 0.53 | 0.66 | 0.44 | 0.56 | 0.53 | 0.00 | 0.43 | 0.50 | 0.33 | 0.76 |
| I16 | 0.60 | 0.54 | 0.49 | 0.60 | 0.46 | 0.51 | 0.56 | 0.00 | 0.63 | 0.60 | 0.47 | 0.60 |
| I17 | 0.22 | 0.56 | 0.11 | 0.58 | 0.27 | 0.61 | 0.19 | 0.00 | 0.06 | 0.13 | 0.16 | 0.54 |
| I18 | 0.40 | 0.52 | 0.38 | 0.43 | 0.42 | 0.49 | 0.44 | 0.00 | 0.40 | 0.41 | 0.44 | 0.48 |
| I19 | 0.40 | 0.61 | 0.51 | 0.61 | 0.53 | 0.59 | 0.53 | 0.07 | 0.39 | 0.50 | 0.51 | 0.60 |
| I20 | 0.45 | 0.72 | 0.31 | 0.72 | 0.33 | 0.78 | 0.43 | 0.00 | 0.14 | 0.15 | 0.08 | 0.72 |
| I21 | 0.22 | 0.57 | 0.15 | 0.26 | 0.22 | 0.32 | 0.20 | 0.00 | 0.16 | 0.17 | 0.22 | 0.47 |
| I22 | 0.26 | 0.40 | 0.24 | 0.53 | 0.23 | 0.47 | 0.28 | 0.00 | 0.24 | 0.27 | 0.23 | 0.42 |
| I23 | 0.48 | 0.62 | 0.52 | 0.52 | 0.47 | 0.47 | 0.49 | 0.31 | 0.47 | 0.49 | 0.48 | 0.58 |
| I24 | 0.86 | 0.86 | 0.85 | 0.88 | 0.84 | 0.89 | 0.87 | 0.00 | 0.79 | 0.85 | 0.81 | 0.89 |
| I25 | 0.69 | 0.70 | 0.74 | 0.89 | 0.72 | 0.79 | 0.81 | 0.00 | 0.72 | 0.84 | 0.82 | 0.74 |
| I26 | 0.38 | 0.37 | 0.14 | 0.61 | 0.49 | 0.71 | 0.21 | 0.00 | 0.12 | 0.12 | 0.10 | 0.35 |
| I27 | 0.48 | 0.57 | 0.64 | 0.80 | 0.61 | 0.76 | 0.68 | 0.00 | 0.42 | 0.55 | 0.27 | 0.77 |
| I28 | 0.55 | 0.69 | 0.47 | 0.69 | 0.54 | 0.69 | 0.58 | 0.00 | 0.50 | 0.58 | 0.54 | 0.71 |
| I29 | 0.72 | 0.80 | 0.49 | 0.76 | 0.71 | 0.77 | 0.67 | 0.00 | 0.49 | 0.57 | 0.54 | 0.75 |
| I30 | 0.38 | 0.24 | 0.33 | 0.52 | 0.35 | 0.42 | 0.38 | 0.00 | 0.28 | 0.36 | 0.30 | 0.39 |

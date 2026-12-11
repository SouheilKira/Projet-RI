# LAB 5: Evaluation of Information Retrieval Systems (MEDLINE)

Information Retrieval, M2 SII, USTHB.

Eleven retrieval models from Labs 1 to 4, plus a pointwise Learning to Rank
model, evaluated on MEDLINE (1,033 documents, 30 queries, 696 relevance
judgments), with a Streamlit dashboard.

## 1. Setup (Windows, VS Code)

Needs Python 3.10 or newer. In the VS Code terminal or the Anaconda Prompt:

```bat
conda activate ir_env
cd path\to\ir_lab5
pip install -r requirements.txt
```

If `ir_env` does not exist yet: `conda create -n ir_env python=3.10`.

In VS Code, choose the `ir_env` interpreter (Ctrl+Shift+P, *Python: Select
Interpreter*). The three entries in *Run and Debug* start the dashboard, the
experiments and the tests.

No NLTK download is needed: the stop-word list is in `data/`.

## 2. Run

```bat
python run_experiments.py          :: rankings, tables and figures (about 1 minute)
python -m streamlit run app.py     :: dashboard at http://localhost:8501
python -m pytest -q tests          :: 97 tests (about 1 minute)
```

The dashboard computes everything itself when it starts (about 40 seconds the
first time) and keeps it in memory. After changing the code or the data, stop it
with Ctrl+C and start it again.

## 3. What is where

```
app.py                    dashboard entry point
run_experiments.py        regenerates results/ and report/figures/
src/config.py             every parameter and course-specific choice
src/data_loader.py        MED.ALL / MED.QRY / MED.REL parsers
src/preprocessing.py      regex tokenizer, stop words, Porter stemmer
src/weighting.py          TF-IDF
src/indexing.py           document-term matrix, inverted index
src/models/               the 11 retrieval models
src/ltr/                  Learning to Rank: features and cross-validated forest
src/evaluation.py         every metric, written from its definition
src/evaluation_runner.py  runs models and metrics, gain, significance, export
src/visualization.py      report figures
ui/                       dashboard pages
tests/                    unit tests, parity with the lab code, app tests
data/                     MEDLINE files and stop words (see data/SOURCE.md)
results/                  generated CSV files and rankings
report/                   report outline, figures, screenshots
```

Main outputs in `results/`:

| File | Content |
|------|---------|
| `metrics.csv` | every metric averaged over the 30 queries |
| `per_query_metrics.csv` | every metric for every query and model |
| `rankings/<model>.csv` | ranked documents with scores and relevance |
| `gain*.csv` | Gain (%) over queries I1 to I10 |
| `pr_interpolated.csv`, `pr_by_rank.csv` | precision-recall curve points |
| `significance.csv` | paired tests against the best model without judgments |
| `dcg_variants.csv` | DCG and nDCG with both common discount formulas |
| `tokenizer_sensitivity.csv` | effect of the two tokenizer regexes |
| `ltr_*.csv` | folds and feature importances |
| `index/` | document-term and inverted files in the Lab 1 format |
| `run_config.json` | parameters, versions and data checksums of the run |

## 4. Preprocessing and models

All models share one pipeline: regex tokenization, NLTK English stop words,
Porter stemming. Weights follow Lab 1:
`w(t,d) = freq / max_freq(d) * log10(1 + N / n_t)`.

| Model | Score |
|-------|-------|
| Vector Space | cosine of the TF-IDF document and the binary query |
| LSI, k = 100 | SVD of the term-document TF-IDF matrix; `q_k = q^T U_k S_k^-1`; cosine with the rows of `V_k` |
| BIR | sum of `c_i = log10(p(1-q) / (q(1-p)))` over query terms in the document |
| without relevance | `p = 0.5`, `q = (n_i + 0.5)/(N + 1)` |
| with relevance | `p = (r_i + 0.5)/(R + 1)`, `q = (n_i - r_i + 0.5)/(N - R + 1)` |
| Extended BIR | sum of `c_i * w(i,d)` (TF-IDF), same `c_i`, with and without relevance |
| BM25, k1 = 1.2, b = 0.75 | `idf = log10((N - n + 0.5)/(n + 0.5))`, saturated and length-normalised tf |
| LM, MLE | `P(w\|d) = tf/N_d` |
| LM, Add-1 | `(tf + 1)/(N_d + \|V\|)` |
| LM, Jelinek-Mercer, lambda = 0.2 | `(1 - lambda) tf/N_d + lambda cf/N_C` |
| LM, Dirichlet | `(tf + mu cf/N_C)/(N_d + mu)`, `mu = 0.3 * N_avg` = 27.94 |

Language models add log probabilities. A query word that appears nowhere in the
collection is ignored. A document with probability zero is not retrieved.

## 5. Evaluation definitions

* Precision, Recall, F1: on the top 20 documents (fewer if fewer are retrieved).
* P@5, P@10: divided by k even if fewer than k documents are retrieved.
* AP: relevant documents never retrieved count as zero.
* Interpolated precision: at recall r, the highest precision at any recall >= r;
  Interpolated AP is the mean over the 11 levels 0.0, 0.1, ..., 1.0.
* DCG@20: binary gains, discount `log2(rank + 1)`.
* Gain (%): `(nDCG - nDCG_baseline) / nDCG_baseline * 100`, each nDCG being the
  mean nDCG@20 of queries I1 to I10; baseline: Vector Space.
* Equal scores are ordered by a fixed random permutation (seed 42), because
  ordering by document ID would favour some queries.

## 6. Learning to Rank

Pointwise approach: a Random Forest regressor (300 trees, `min_samples_leaf = 5`,
`max_features = sqrt`) predicts relevance from 24 features: nine retrieval
scores, the same nine scaled to [0, 1] within the query, and six overlap and
length features.

Leakage protection: 5-fold cross-validation **by query**. A query is ranked only
by a forest trained on the other four folds, the features never receive
relevance judgments, and the forest settings were fixed beforehand and not tuned.

## 7. Choices to check against the lecture notes

The assignment or the lab material does not settle these. Change the value in
`src/config.py` and run `python run_experiments.py` again.

| Choice | Used here | Setting |
|--------|-----------|---------|
| Tokenizer | regex printed in the Lab 1 and 2 sheets (the group's `lab1.py` uses another; effect on MAP about 0.002 or less) | `TOKEN_REGEX` |
| DCG discount | `log2(i+1)` | `DCG_DISCOUNT` |
| Jelinek-Mercer lambda | weight of the collection model, as in the Lab 4 code | `JM_LAMBDA` |
| Retrieved set for P, R, F1 | top 20 | `RETRIEVED_CUTOFF` |
| Gain baseline | Vector Space | `GAIN_BASELINE` (also selectable in the app) |

**Models "with relevance data"** estimate their weights from the judgments of the
very query they are evaluated on, as the assignment asks. Their results are
optimistic and should not be compared as equals with the others.

## 8. Reproducibility

* All random choices use fixed seeds.
* The results in this folder were produced with Python 3.10 and the versions in
  `requirements-lock.txt`: `pip install -r requirements-lock.txt`.
* The 11 retrieval models gave identical rankings in every environment tested
  (Python 3.10 and 3.13). Learning to Rank depends on the scikit-learn version:
  with 1.3.0 or 1.9.1 its metrics differ from those here by less than 0.001.
* The project was built and tested on Linux. It uses no Linux-specific code, but
  it **has not been run on Windows**; run the tests once on your machine.

## 9. Problems

| Message | Fix |
|---------|-----|
| `streamlit` is not recognised | use `python -m streamlit run app.py` |
| Port 8501 is already in use | add `--server.port 8502` |
| "The project data could not be loaded" | check that the three MED files are in `data/` |
| `No module named ...` | the wrong interpreter is active; `conda activate ir_env` |

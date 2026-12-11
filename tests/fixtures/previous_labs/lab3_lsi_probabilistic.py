"""
LAB 3 - LSI and Probabilistic Models (Information Retrieval, M2 SII, USTHB)

Models implemented
    1. LSI (SVD, K=3)
    2. Classic BIR  - without learning data (smoothed)
    3. Classic BIR  - with learning data    (smoothed)
    4. Extended BIR - without learning data (smoothed, TF-IDF doc weights)
    5. Extended BIR - with learning data    (smoothed, TF-IDF doc weights)
    6. BM25 (k1 = 1.5, b = 0.75)

Install:   pip install numpy nltk
Run:       python lab3_lsi_probabilistic.py

!!! BEFORE RUNNING - fill in the collection D1..D6 !!!
    Either edit the DOCS dictionary below, or put the texts in a folder
    called "docs" next to this file (D1.txt, D2.txt, ... D6.txt).

!!! CHECK THE FORMULAS against YOUR lecture notes !!!
    The formulas below are the usual ones, but notations differ between
    lecturers. Every formula that could differ is isolated in a small function
    marked  "# FORMULA".
"""
import glob
import math
import os
import re

import numpy as np
from nltk.stem import PorterStemmer

# ==========================================================================
# 0. DATA  (to be completed / checked)
# ==========================================================================
DOCS = {
    "D1": "PASTE TEXT OF D1 HERE",
    "D2": "PASTE TEXT OF D2 HERE",
    "D3": "PASTE TEXT OF D3 HERE",
    "D4": "PASTE TEXT OF D4 HERE",
    "D5": "PASTE TEXT OF D5 HERE",
    "D6": "PASTE TEXT OF D6 HERE",
}

QUERIES = {
    "q1": "large language models for information retrieval and ranking",
    "q2": "LLM for information retrieval and Ranking",
    "q3": "query Reformulation in information retrieval",
    "q4": "ranking Documents",
    "q5": "Optimizing recommendation systems with LLMs by leveraging item metadata",
}

# Learning data (relevant documents per query) - from the lab sheet
RELEVANT = {
    "q1": {"D2", "D4"},
    "q2": {"D2", "D4"},
    "q3": {"D4", "D1"},
    "q4": {"D2", "D1"},
    "q5": {"D3", "D6"},
}

K_LSI = 3          # number of latent dimensions
K1, B = 1.5, 0.75  # BM25 parameters

# Tokenization regex: use the one specified in Lab 1 (this is a generic default)
TOKEN_REGEX = r"(?:[A-Za-z]\.){2,}|\d+(?:[.,]\d+)*|[A-Za-z]+(?:-[A-Za-z]+)*"

# ==========================================================================
# 1. PREPROCESSING  (tokenization -> stop words -> Porter stemming)
# ==========================================================================
_FALLBACK_STOPWORDS = set("""a about above after again all am an and any are as at be because been before being
below between both but by can did do does doing down during each few for from further had has have having he her
here hers him his how i if in into is it its me more most my no nor not of off on once only or other our out over
own same she should so some such than that the their them then there these they this those through to too under
until up very was we were what when where which while who whom why will with you your""".split())


def get_stopwords():
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except Exception:  # corpus not downloaded -> built-in list
        return _FALLBACK_STOPWORDS


STOP = get_stopwords()
STEM = PorterStemmer()
_tok = re.compile(TOKEN_REGEX)


def preprocess(text):
    tokens = _tok.findall(text.lower())
    return [STEM.stem(t) for t in tokens if t not in STOP]


def _doc_sort_key(path):
    match = re.search(r"\d+", os.path.basename(path))
    if not match:
        return (1 << 31, os.path.basename(path))
    return (int(match.group(0)), os.path.basename(path))


def load_docs():
    """Prefer D*.txt files anywhere under the script's parent directory, then fall back to DOCS."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    matches = []

    for root, _, files in os.walk(base_dir):
        for name in files:
            if re.fullmatch(r"D\d+\.txt", name, flags=re.IGNORECASE):
                matches.append(os.path.join(root, name))

    if matches:
        docs = {}
        for path in sorted(matches, key=_doc_sort_key):
            doc_id = os.path.splitext(os.path.basename(path))[0]
            with open(path, encoding="utf-8") as fh:
                docs[doc_id] = fh.read()
        return docs

    for folder in (
        os.path.join(base_dir, "docs"),
        os.path.join(base_dir, "collection"),
        os.path.join(base_dir, "Collection"),
        os.path.join(base_dir, "collection", "Collection"),
        os.path.join(base_dir, "collection", "collection"),
        os.path.join(base_dir, ".."),
    ):
        if not os.path.isdir(folder):
            continue
        files = sorted(glob.glob(os.path.join(folder, "D*.txt")), key=_doc_sort_key)
        if files:
            return {os.path.splitext(os.path.basename(p))[0]: open(p, encoding="utf-8").read() for p in files}

    return DOCS


# ==========================================================================
# 2. INDEX (Lab 1): frequency matrix, TF-IDF matrix, binary matrix
# ==========================================================================
class Index:
    def __init__(self, docs):
        self.doc_ids = list(docs)
        self.tokens = {d: preprocess(t) for d, t in docs.items()}
        self.vocab = sorted({t for toks in self.tokens.values() for t in toks})
        self.t2i = {t: i for i, t in enumerate(self.vocab)}
        self.N = len(self.doc_ids)

        m, n = len(self.vocab), self.N
        self.F = np.zeros((m, n))                      # raw frequencies (terms x docs)
        for j, d in enumerate(self.doc_ids):
            for t in self.tokens[d]:
                self.F[self.t2i[t], j] += 1

        self.Bin = (self.F > 0).astype(float)          # binary term-document matrix
        self.n_i = self.Bin.sum(axis=1)                # document frequency of each term
        self.dl = self.F.sum(axis=0)                   # document lengths
        self.avgdl = self.dl.mean()

        self.W = self.tfidf()                          # TF-IDF matrix

    # FORMULA: TF-IDF  (default: tf = freq / max freq in the doc ; idf = log10(N / n_i + 1))
    def tfidf(self):
        maxf = self.F.max(axis=0)
        maxf[maxf == 0] = 1
        tf = self.F / maxf
        idf = np.log10(self.N / self.n_i + 1)
        return tf * idf[:, None]

    def query_terms(self, q):
        """Preprocessed query terms that exist in the vocabulary (unique, ordered)."""
        seen, out = set(), []
        for t in preprocess(q):
            if t in self.t2i and t not in seen:
                seen.add(t)
                out.append(t)
        return out

    def query_vector(self, q):
        """Binary query vector over the vocabulary."""
        v = np.zeros(len(self.vocab))
        for t in self.query_terms(q):
            v[self.t2i[t]] = 1
        return v


# ==========================================================================
# 3. MODELS
# ==========================================================================
# ---- 3.1 LSI --------------------------------------------------------------
def lsi_scores(idx, q, k=K_LSI):
    U, S, VT = np.linalg.svd(idx.W, full_matrices=False)
    k = min(k, len(S))
    Uk, Sk, Vk = U[:, :k], np.diag(S[:k]), VT[:k, :].T   
    qv = idx.query_vector(q)                             
    qk = qv @ Uk @ np.linalg.inv(Sk)
    scores = []
    for j in range(idx.N):
        dj = Vk[j]
        den = np.linalg.norm(qk) * np.linalg.norm(dj)
        scores.append(float(qk @ dj / den) if den > 0 else 0.0)
    return np.array(scores)


# ---- 3.2 Probabilistic term weights ----------------------------------------
# FORMULA: smoothed BIR weight of a term
#   without learning data:  p_i = 0.5            q_i = (n_i + 0.5) / (N + 1)
#   with learning data:     p_i = (r_i + 0.5) / (R + 1)
#                           q_i = (n_i - r_i + 0.5) / (N - R + 1)
#   c_i = log10( p_i (1 - q_i) / ( q_i (1 - p_i) ) )
def bir_weight(n_i, N, r_i=None, R=None):
    if r_i is None:
        p, q = 0.5, (n_i + 0.5) / (N + 1)
    else:
        p, q = (r_i + 0.5) / (R + 1), (n_i - r_i + 0.5) / (N - R + 1)
    return math.log10(p * (1 - q) / (q * (1 - p)))


def term_weights(idx, qid, q, learning):
    """c_i for each term of the query (dict term_index -> weight)."""
    terms = idx.query_terms(q)
    weights = {}
    if learning:
        rel_cols = [idx.doc_ids.index(d) for d in RELEVANT[qid]]
        R = len(rel_cols)
    for t in terms:
        i = idx.t2i[t]
        if learning:
            r_i = idx.Bin[i, rel_cols].sum()
            weights[i] = bir_weight(idx.n_i[i], idx.N, r_i, R)
        else:
            weights[i] = bir_weight(idx.n_i[i], idx.N)
    return weights


# ---- 3.3 Classic BIR: RSV = sum over query terms present in d of c_i -------
def classic_bir_scores(idx, qid, q, learning):
    w = term_weights(idx, qid, q, learning)
    return np.array([sum(c * idx.Bin[i, j] for i, c in w.items()) for j in range(idx.N)])


# ---- 3.4 Extended BIR: document weights = TF-IDF, query binary -------------
#   RSV(q, d) = sum_i  q_i * w_ij * c_i
def extended_bir_scores(idx, qid, q, learning):
    w = term_weights(idx, qid, q, learning)
    return np.array([sum(c * idx.W[i, j] for i, c in w.items()) for j in range(idx.N)])


# ---- 3.5 BM25 ----------------------------------------------------------------
# FORMULA: idf_i = log10( (N - n_i + 0.5) / (n_i + 0.5) )
#          RSV = sum_i idf_i * tf_ij (k1 + 1) / ( tf_ij + k1 (1 - b + b * dl_j / avgdl) )
def bm25_scores(idx, q, k1=K1, b=B):
    scores = np.zeros(idx.N)
    for t in idx.query_terms(q):
        i = idx.t2i[t]
        idf = math.log10((idx.N - idx.n_i[i] + 0.5) / (idx.n_i[i] + 0.5))
        for j in range(idx.N):
            tf = idx.F[i, j]
            norm = tf + k1 * (1 - b + b * idx.dl[j] / idx.avgdl)
            scores[j] += idf * tf * (k1 + 1) / norm
    return scores


# ==========================================================================
# 4. RANKING + DISPLAY
# ==========================================================================
def rank(idx, scores):
    order = sorted(range(idx.N), key=lambda j: (-scores[j], j))   # decreasing, ties by doc order
    return [(idx.doc_ids[j], float(scores[j])) for j in order]


def show(title, ranking):
    print(f"  {title}")
    print("    " + "  >  ".join(f"{d} ({s:.4f})" for d, s in ranking))


def main():
    docs = load_docs()
    if any(t.startswith("PASTE TEXT") for t in docs.values()):
        raise SystemExit("Fill in the collection first: edit DOCS in this file or create docs/D1.txt ... D6.txt")

    idx = Index(docs)
    print(f"{idx.N} documents, {len(idx.vocab)} index terms after stop-word removal and Porter stemming")
    print("Vocabulary:", idx.vocab)
    print("\nTF-IDF matrix W (terms x documents):")
    print("%-14s" % "" + "".join("%9s" % d for d in idx.doc_ids))
    for t, row in zip(idx.vocab, idx.W):
        print("%-14s" % t + "".join("%9.4f" % v for v in row))

    all_results = {}
    for qid, q in QUERIES.items():
        print("\n" + "=" * 78)
        print(f"{qid}: {q}")
        print(f"  query terms (stemmed, in vocabulary): {idx.query_terms(q)}")
        print("=" * 78)
        models = {
            "LSI (K=3)":                         lsi_scores(idx, q),
            "Classic BIR - without learning":    classic_bir_scores(idx, qid, q, learning=False),
            "Classic BIR - with learning":       classic_bir_scores(idx, qid, q, learning=True),
            "Extended BIR - without learning":   extended_bir_scores(idx, qid, q, learning=False),
            "Extended BIR - with learning":      extended_bir_scores(idx, qid, q, learning=True),
            "BM25 (k1=1.5, b=0.75)":             bm25_scores(idx, q),
        }
        for name, sc in models.items():
            r = rank(idx, sc)
            show(name, r)
            all_results[(qid, name)] = r
        print(f"  Known relevant documents for {qid}: {sorted(RELEVANT[qid])}")

    # save everything
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab3_results.txt")
    with open(out, "w", encoding="utf-8") as f:
        for (qid, name), r in all_results.items():
            f.write(f"{qid} | {name} | " + " > ".join(f"{d}:{s:.4f}" for d, s in r) + "\n")
    print(f"\nAll rankings saved to {out}")


if __name__ == "__main__":
    main()

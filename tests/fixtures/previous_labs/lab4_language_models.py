"""
LAB 4 - Language Models for IR (Information Retrieval, M2 SII, USTHB)

Unigram language model of each document, query likelihood  P(q|d) = prod_w P(w|d)

Models
    1. Unsmoothed (MLE)
    2. Add-1 (Laplace)
    3. Good-Turing  ("normal" or "approx", see GT_MODE below)
    4. Jelinek-Mercer (lambda = 0.4)
    5. Dirichlet (mu = 0.3 x N_avg)

Install:   pip install nltk
Run:       python lab4_language_models.py

!!! BEFORE RUNNING - fill in the collection D1..D6 !!!
    Edit the DOCS dictionary below, or put D1.txt ... D6.txt in a folder "docs"
    next to this file.

!!! CHECK THE FORMULAS against YOUR lecture notes !!!
    Each smoothing formula is isolated in its own function marked "# FORMULA".
"""
import glob
import math
import os
import re

from nltk.stem import PorterStemmer

# ==========================================================================
# 0. DATA AND PARAMETERS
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

LAMBDA = 0.4          # Jelinek-Mercer
MU_FACTOR = 0.3       # Dirichlet: mu = 0.3 x N_avg
GT_MODE = "normal"    # Good-Turing: "normal" or "approx" (see good_turing())

# Tokenization regex: use the one specified in Lab 1 (this is a generic default)
TOKEN_REGEX = r"(?:[A-Za-z]\.){2,}|\d+(?:[.,]\d+)*|[A-Za-z]+(?:-[A-Za-z]+)*"

# ==========================================================================
# 1. PREPROCESSING (same as Lab 1: tokenization -> stop words -> Porter)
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
    except Exception:
        return _FALLBACK_STOPWORDS


STOP = get_stopwords()
STEM = PorterStemmer()
_tok = re.compile(TOKEN_REGEX)


def preprocess(text):
    return [STEM.stem(t) for t in _tok.findall(text.lower()) if t not in STOP]


def load_docs():
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")
    if os.path.isdir(folder):
        files = sorted(glob.glob(os.path.join(folder, "D*.txt")),
                       key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
        if files:
            return {os.path.splitext(os.path.basename(p))[0]: open(p, encoding="utf-8").read() for p in files}
    return DOCS


# ==========================================================================
# 2. STATISTICS: vocabularies, tf(w,d), cf(w,C)
# ==========================================================================
class Collection:
    def __init__(self, docs):
        self.doc_ids = list(docs)
        self.tokens = {d: preprocess(t) for d, t in docs.items()}

        # tf(w, d): number of occurrences of w in d
        self.tf = {}
        for d, toks in self.tokens.items():
            c = {}
            for w in toks:
                c[w] = c.get(w, 0) + 1
            self.tf[d] = c

        self.Nd = {d: len(t) for d, t in self.tokens.items()}   # document lengths
        self.Vd = {d: set(c) for d, c in self.tf.items()}       # vocabulary of each document

        # cf(w, C): number of occurrences of w in the whole collection
        self.cf = {}
        for c in self.tf.values():
            for w, f in c.items():
                self.cf[w] = self.cf.get(w, 0) + f
        self.V = set(self.cf)                                   # collection vocabulary
        self.NC = sum(self.Nd.values())                         # total number of tokens
        self.Navg = self.NC / len(self.doc_ids)                 # average document length

    # FORMULA: P(w|C) = cf(w, C) / N_C
    def p_coll(self, w):
        return self.cf.get(w, 0) / self.NC

    def query_terms(self, q):
        """Preprocessed query terms (repeats kept). Terms absent from the collection are dropped."""
        toks = preprocess(q)
        return [w for w in toks if w in self.V], [w for w in toks if w not in self.V]


# ==========================================================================
# 3. LANGUAGE MODELS: P(w | d)
# ==========================================================================
# ---- 3.1 MLE ---------------------------------------------------------------
# FORMULA: P(w|d) = tf(w,d) / N_d
def p_mle(col, d, w):
    return col.tf[d].get(w, 0) / col.Nd[d]


# ---- 3.2 Add-1 (Laplace) -----------------------------------------------------
# FORMULA: P(w|d) = (tf(w,d) + 1) / (N_d + |V|)       V = collection vocabulary
def p_laplace(col, d, w):
    return (col.tf[d].get(w, 0) + 1) / (col.Nd[d] + len(col.V))


# ---- 3.3 Good-Turing ----------------------------------------------------------
# N_r = number of distinct words that occur exactly r times in d.
#   r*  = (r + 1) * N_{r+1} / N_r          P(w|d) = r* / N_d   (seen words, r = tf(w,d))
#   unseen words:  P(w|d) = N_1 / (N_0 * N_d),  N_0 = |V| - |V_d|
# "normal":  uses the observed N_r. When N_{r+1} = 0 (no word occurs r+1 times, always the
#            case for the highest frequency) r* would be 0, so we keep r* = r.
# "approx":  smooths N_r with a log-linear fit  log N_r = a + b log r  (Simple Good-Turing
#            idea) and uses S(r) in place of N_r.
def good_turing(col, d, mode=GT_MODE):
    freq_of_freq = {}
    for f in col.tf[d].values():
        freq_of_freq[f] = freq_of_freq.get(f, 0) + 1          # N_r
    Nd = col.Nd[d]
    N0 = len(col.V) - len(col.Vd[d])

    fit = None
    if mode == "approx" and len(freq_of_freq) >= 2:
        xs = [math.log(r) for r in freq_of_freq]
        ys = [math.log(n) for n in freq_of_freq.values()]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        a = my - b * mx
        fit = lambda r: math.exp(a + b * math.log(r))

    def N(r):
        return fit(r) if fit else freq_of_freq.get(r, 0)

    r_star = {}
    for r in freq_of_freq:
        if fit:
            r_star[r] = (r + 1) * N(r + 1) / N(r)
        else:
            r_star[r] = (r + 1) * N(r + 1) / N(r) if N(r + 1) > 0 else r

    p_unseen = (freq_of_freq.get(1, 0) / (N0 * Nd)) if N0 > 0 else 0.0
    return r_star, p_unseen


def p_good_turing(col, d, w, _cache={}):
    key = (d, GT_MODE)
    if key not in _cache:
        _cache[key] = good_turing(col, d)
    r_star, p_unseen = _cache[key]
    r = col.tf[d].get(w, 0)
    return r_star[r] / col.Nd[d] if r > 0 else p_unseen


# ---- 3.4 Jelinek-Mercer -------------------------------------------------------
# FORMULA: P(w|d) = (1 - lambda) * tf(w,d)/N_d + lambda * cf(w,C)/N_C
def p_jelinek_mercer(col, d, w, lam=LAMBDA):
    return (1 - lam) * p_mle(col, d, w) + lam * col.p_coll(w)


# ---- 3.5 Dirichlet ------------------------------------------------------------
# FORMULA: P(w|d) = ( tf(w,d) + mu * P(w|C) ) / ( N_d + mu )      mu = 0.3 * N_avg
def p_dirichlet(col, d, w):
    mu = MU_FACTOR * col.Navg
    return (col.tf[d].get(w, 0) + mu * col.p_coll(w)) / (col.Nd[d] + mu)


MODELS = {
    "1. MLE (unsmoothed)":            p_mle,
    "2. Add-1 (Laplace)":             p_laplace,
    f"3. Good-Turing ({GT_MODE})":    p_good_turing,
    f"4. Jelinek-Mercer (l={LAMBDA})": p_jelinek_mercer,
    "5. Dirichlet":                   p_dirichlet,
}


# ==========================================================================
# 4. QUERY LIKELIHOOD, RANKING, DISPLAY
# ==========================================================================
def likelihood(col, d, terms, p_fn):
    """P(q|d) = product of P(w|d) over the query terms."""
    prob = 1.0
    for w in terms:
        prob *= p_fn(col, d, w)
    return prob


def rank(col, scores):
    order = sorted(col.doc_ids, key=lambda d: (-scores[d], col.doc_ids.index(d)))
    return [(d, scores[d]) for d in order]


def main():
    docs = load_docs()
    if any(t.startswith("PASTE TEXT") for t in docs.values()):
        raise SystemExit("Fill in the collection first: edit DOCS in this file or create docs/D1.txt ... D6.txt")

    col = Collection(docs)
    mu = MU_FACTOR * col.Navg

    print(f"Collection: {len(col.doc_ids)} documents, |V| = {len(col.V)} terms, N_C = {col.NC} tokens")
    print(f"N_avg = {col.Navg:.3f}  ->  Dirichlet mu = {MU_FACTOR} x N_avg = {mu:.3f}   |   Jelinek-Mercer lambda = {LAMBDA}")
    print("\nPer document:  N_d (length)   |V_d| (distinct terms)")
    for d in col.doc_ids:
        print(f"  {d}:  N_d = {col.Nd[d]:3d}   |V_d| = {len(col.Vd[d]):3d}")

    results = []
    for qid, q in QUERIES.items():
        terms, ignored = col.query_terms(q)
        print("\n" + "=" * 78)
        print(f"{qid}: {q}")
        print(f"  query terms used: {terms}")
        if ignored:
            print(f"  ignored (not in the collection): {ignored}")
        print("=" * 78)
        for name, p_fn in MODELS.items():
            scores = {d: likelihood(col, d, terms, p_fn) for d in col.doc_ids}
            r = rank(col, scores)
            line = "  >  ".join(f"{d} ({s:.3e})" for d, s in r)
            print(f"  {name}\n    {line}")
            results.append(f"{qid} | {name} | " + " > ".join(f"{d}:{s:.3e}" for d, s in r))

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lab4_results.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(results))
    print(f"\nAll rankings saved to {out}")


if __name__ == "__main__":
    main()

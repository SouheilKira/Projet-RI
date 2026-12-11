"""
LAB 2 - Basic Information Retrieval Models
  Task 1: Classic Boolean, Fuzzy Boolean, Extended Boolean (p-norm)
  Task 2: Vector Space Model (Inner Product, Cosine, Jaccard)

Put this file in the SAME folder as lab1.py (it reads the files lab1.py wrote
in the 'output' folder: DocTermWeighted_Porter_regex.txt and
InvertedIndexWeighted_Porter_regex.txt). Run lab1.py first if they are missing.
"""
import os
import re
import sys
import math
import subprocess

# --- Auto-use the ir_env Python, whatever button/extension launched this file ---
try:
    import nltk
except ModuleNotFoundError:
    home = os.path.expanduser("~")
    candidates = [
        os.path.join(home, "anaconda3", "envs", "ir_env", "python.exe"),
        os.path.join(home, "miniconda3", "envs", "ir_env", "python.exe"),
        r"C:\ProgramData\anaconda3\envs\ir_env\python.exe",
        os.path.join(home, "anaconda3", "envs", "ir_env", "bin", "python"),
    ]
    ir_python = next((p for p in candidates if os.path.exists(p)), None)
    if ir_python and os.path.abspath(sys.executable) != os.path.abspath(ir_python):
        print("nltk not found in this Python, relaunching with:", ir_python, flush=True)
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        result = subprocess.run([ir_python, os.path.abspath(__file__)],
                                capture_output=True, text=True,
                                encoding="utf-8", errors="replace", env=env)
        try:
            sys.stdout.reconfigure(errors="replace")
        except Exception:
            pass
        print(result.stdout or "")
        if result.stderr:
            print(result.stderr)
        sys.exit(result.returncode)
    print("nltk is not installed and ir_env was not found.\n"
          "Run in the terminal:  conda activate ir_env  then  conda install nltk")
    sys.exit(1)

from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from nltk.stem import PorterStemmer

nltk.download("stopwords", quiet=True)

BASE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(BASE, "output")
DOCTERM_FILE = os.path.join(OUTPUT_PATH, "DocTermWeighted_Porter_regex.txt")
INVERTED_FILE = os.path.join(OUTPUT_PATH, "InvertedIndexWeighted_Porter_regex.txt")
RESULTS_FILE = os.path.join(OUTPUT_PATH, "Lab2_results.txt")

P_NORM = 2  # p value for the Extended Boolean model

# ---------------------------------------------------------------
# Preprocessing (same pipeline as Lab 1: regex tokens, stopwords, Porter)
# ---------------------------------------------------------------
REGEX = (
    r"\.{3}"
    r"|(?:[A-Za-z]\.){2,}"
    r"|\d+(?:[.,]\d+)*[A-Za-z]*"
    r"|[A-Za-z]+"
)
tokenizer = RegexpTokenizer(REGEX)
STOP = set(stopwords.words("english"))
porter = PorterStemmer()


def preprocess(text):
    terms = tokenizer.tokenize(text)
    terms = [t for t in terms if t.lower() not in STOP]
    terms = [porter.stem(t) for t in terms]
    return [t for t in terms if t]


# ---------------------------------------------------------------
# Load the Lab 1 index files
# ---------------------------------------------------------------
def load_indexes():
    for f in (DOCTERM_FILE, INVERTED_FILE):
        if not os.path.exists(f):
            print("Missing file:", f)
            print("Run lab1.py first (same folder), then run lab2.py again.")
            sys.exit(1)

    doc_term = {}    # doc -> {term: (freq, weight)}
    with open(DOCTERM_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 4:
                d, t, fr, w = parts
                doc_term.setdefault(d, {})[t] = (int(fr), float(w))

    inverted = {}    # term -> {doc: (freq, weight)}
    with open(INVERTED_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 4:
                t, d, fr, w = parts
                inverted.setdefault(t, {})[d] = (int(fr), float(w))

    docs = sorted(doc_term, key=lambda d: int("".join(c for c in d if c.isdigit()) or 0))
    return docs, doc_term, inverted


# ---------------------------------------------------------------
# Boolean query parser:  OR < AND < NOT, parentheses define precedence
# AST nodes: ("TERM", stem) | ("AND", [..]) | ("OR", [..]) | ("NOT", node)
# ---------------------------------------------------------------
def lex(query):
    return re.findall(r"\(|\)|[^\s()]+", query)


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def eat(self):
        tok = self.peek()
        self.i += 1
        return tok

    def parse_or(self):
        nodes = [self.parse_and()]
        while self.peek() == "OR":
            self.eat()
            nodes.append(self.parse_and())
        nodes = [n for n in nodes if n is not None]
        if not nodes:
            return None
        return nodes[0] if len(nodes) == 1 else ("OR", nodes)

    def parse_and(self):
        nodes = [self.parse_not()]
        while self.peek() == "AND":
            self.eat()
            nodes.append(self.parse_not())
        nodes = [n for n in nodes if n is not None]
        if not nodes:
            return None
        return nodes[0] if len(nodes) == 1 else ("AND", nodes)

    def parse_not(self):
        if self.peek() == "NOT":
            self.eat()
            inner = self.parse_not()
            return None if inner is None else ("NOT", inner)
        return self.parse_atom()

    def parse_atom(self):
        tok = self.eat()
        if tok == "(":
            node = self.parse_or()
            if self.peek() == ")":
                self.eat()
            return node
        stems = preprocess(tok)            # same pipeline as documents
        if not stems:
            return None                    # stop word -> ignored
        if len(stems) == 1:
            return ("TERM", stems[0])
        return ("AND", [("TERM", s) for s in stems])


def parse_query(query):
    return Parser(lex(query)).parse_or()


def to_string(node):
    kind = node[0]
    if kind == "TERM":
        return node[1]
    if kind == "NOT":
        return "NOT " + to_string(node[1])
    return "(" + f" {kind} ".join(to_string(n) for n in node[1]) + ")"


# ---------------------------------------------------------------
# Evaluation of a Boolean query for one document
#   classic  : term = 1 if present else 0, AND = min, OR = max (pure logic)
#   fuzzy    : term = TF-IDF weight in [0,1], AND = min, OR = max, NOT = 1-x
#   extended : term = TF-IDF weight, p-norm AND / OR
# ---------------------------------------------------------------
def term_value(term, doc, inverted, model):
    entry = inverted.get(term, {}).get(doc)
    if entry is None:
        return 0.0
    return 1.0 if model == "classic" else entry[1]


def evaluate(node, doc, inverted, model):
    kind = node[0]
    if kind == "TERM":
        return term_value(node[1], doc, inverted, model)
    if kind == "NOT":
        return 1.0 - evaluate(node[1], doc, inverted, model)

    vals = [evaluate(n, doc, inverted, model) for n in node[1]]
    n = len(vals)
    if model in ("classic", "fuzzy"):
        return min(vals) if kind == "AND" else max(vals)
    # Extended Boolean (p-norm)
    if kind == "OR":
        return (sum(v ** P_NORM for v in vals) / n) ** (1.0 / P_NORM)
    return 1.0 - (sum((1.0 - v) ** P_NORM for v in vals) / n) ** (1.0 / P_NORM)


def run_boolean(query, docs, inverted, model):
    ast = parse_query(query)
    scores = {d: evaluate(ast, d, inverted, model) for d in docs}
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return ast, ranked


# ---------------------------------------------------------------
# Vector Space Model (binary query weights, TF-IDF document weights)
# ---------------------------------------------------------------
def vsm_scores(query, docs, doc_term):
    q_terms = sorted(set(preprocess(query)))        # binary weights: 1 per term
    q_norm_sq = len(q_terms)
    results = {"Inner Product": {}, "Cosine": {}, "Jaccard": {}}
    for d in docs:
        weights = doc_term[d]
        dot = sum(weights[t][1] for t in q_terms if t in weights)
        d_norm_sq = sum(w * w for _, w in weights.values())
        results["Inner Product"][d] = dot
        denom_cos = math.sqrt(d_norm_sq) * math.sqrt(q_norm_sq)
        results["Cosine"][d] = dot / denom_cos if denom_cos else 0.0
        denom_jac = q_norm_sq + d_norm_sq - dot
        results["Jaccard"][d] = dot / denom_jac if denom_jac else 0.0
    return q_terms, results


def rank(scores):
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def main():
    lines = []

    def out(text=""):
        print(text)
        lines.append(text)

    docs, doc_term, inverted = load_indexes()
    out(f"Loaded {len(docs)} documents and {len(inverted)} terms.")

    # ---------------- Task 1 ----------------
    test_query = "(query AND reformulation) OR (Language AND model)"
    out("\n" + "=" * 70)
    out("TASK 1 - BOOLEAN MODELS")
    out("=" * 70)
    out(f"Query: {test_query}")

    titles = {
        "classic": "1) Classic Boolean Model",
        "fuzzy": "2) Fuzzy Boolean Model (min / max)",
        "extended": f"3) Extended Boolean Model (p-norm, p={P_NORM})",
    }
    for model in ("classic", "fuzzy", "extended"):
        ast, ranked = run_boolean(test_query, docs, inverted, model)
        out("\n" + titles[model])
        out("Preprocessed query: " + to_string(ast))
        if model == "classic":
            retrieved = [d for d, s in ranked if s == 1.0]
            out("Retrieved documents: " + (", ".join(sorted(retrieved)) if retrieved else "none"))
            for d, s in ranked:
                out(f"  {d}: {'RELEVANT' if s == 1.0 else 'not relevant'}")
        else:
            out("Ranking (degree of match):")
            for pos, (d, s) in enumerate(ranked, 1):
                out(f"  {pos}. {d}  {s:.4f}")

    # ---------------- Task 2 ----------------
    queries = {
        "q1": "large language models for information retrieval and ranking",
        "q2": "LLM for information retrieval and Ranking",
        "q3": "query Reformulation in information retrieval",
        "q4": "ranking Documents",
        "q5": "Optimizing recommendation systems with LLMs by leveraging item metadata",
    }
    out("\n" + "=" * 70)
    out("TASK 2 - VECTOR SPACE MODEL (binary query weights, TF-IDF docs)")
    out("=" * 70)
    for qid, text in queries.items():
        q_terms, results = vsm_scores(text, docs, doc_term)
        out(f"\n{qid}: {text}")
        out("Query terms after preprocessing: " + ", ".join(q_terms))
        for measure, scores in results.items():
            out(f"  [{measure}]")
            for pos, (d, s) in enumerate(rank(scores), 1):
                out(f"    {pos}. {d}  {s:.4f}")

    os.makedirs(OUTPUT_PATH, exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nResults also saved in: {RESULTS_FILE}")


if __name__ == "__main__":
    main()

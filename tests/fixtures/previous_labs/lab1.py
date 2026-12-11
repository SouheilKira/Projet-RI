"""
LAB 1 - Information Representation / Indexation
Run with the ir_env interpreter.

Folder layout expected (next to this file):
    lab1.py
    collection/   <- put D1.txt ... D6.txt here
    output/       <- created automatically
"""
import os
import re
import sys
import math
import subprocess
from collections import Counter, OrderedDict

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

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer
from nltk.stem import PorterStemmer, LancasterStemmer

nltk.download("stopwords", quiet=True)

BASE = os.path.dirname(os.path.abspath(__file__))
COLLECTION_PATH = os.path.join(BASE, "collection")
OUTPUT_PATH = os.path.join(BASE, "output")
os.makedirs(OUTPUT_PATH, exist_ok=True)

STOP = set(stopwords.words("english"))

# ---------------------------------------------------------------
# Tokenizers
# ---------------------------------------------------------------
# Words, decimals, abbreviations (A.I.), ellipses (...), percentages
REGEX = (
    r"\.{3}"                          # ellipsis
    r"|(?:[A-Za-z]\.){2,}"            # abbreviations like A.I., D.Z.A.
    r"|\d+(?:[.,]\d+)*[A-Za-z]*"      # numbers: 2025, 1.75B, 120.50M
    r"|[A-Za-z]+"                     # simple words
)
regex_tokenizer = RegexpTokenizer(REGEX)


def tokenize_split(text):
    return text.split()


def tokenize_regex(text):
    return regex_tokenizer.tokenize(text)


TOKENIZERS = {"split": tokenize_split, "regex": tokenize_regex}

# ---------------------------------------------------------------
# Stopwords + stemming
# ---------------------------------------------------------------
porter = PorterStemmer()
lancaster = LancasterStemmer()
STEMMERS = {"Porter": porter.stem, "Lancaster": lancaster.stem}


def remove_stopwords(terms):
    return [t for t in terms if t.lower() not in STOP]


# ---------------------------------------------------------------
# PART A - Demo on the example sentence (sections 2 to 5 of the lab)
# ---------------------------------------------------------------
def demo():
    text = ("In 2025, Dr. A.I. Research-Lab released GPT-5.0 with "
            "1.75B parameters \u2014 costing $120.50M!It outperforms BERT, "
            "RoBERTa, etc... and supports 100+ languages.")

    print("=== split() ===")
    print(tokenize_split(text))

    print("\n=== RegexpTokenizer ===")
    terms = tokenize_regex(text)
    print(terms)

    print("\n=== Without stopwords ===")
    no_stop = remove_stopwords(terms)
    print(no_stop)

    print("\n=== Porter ===")
    terms_porter = [porter.stem(t) for t in no_stop]
    print(terms_porter)

    print("\n=== Lancaster ===")
    print([lancaster.stem(t) for t in no_stop])

    print("\n=== Frequency dictionary (Porter) ===")
    freqs = {}
    for t in terms_porter:
        freqs[t] = freqs.get(t, 0) + 1
    print(freqs)
    print(nltk.FreqDist(terms_porter))
    print(OrderedDict(sorted(freqs.items())))


# ---------------------------------------------------------------
# PART B - Exercise 1 and 2 on the collection
# ---------------------------------------------------------------
def doc_sort_key(doc_id):
    digits = "".join(c for c in doc_id if c.isdigit())
    return int(digits) if digits else 0


def read_collection(path):
    """Read every file named like D1.txt, D2.txt ... (case-insensitive),
    looking in the folder and all its subfolders."""
    documents = {}
    if not os.path.isdir(path):
        return documents
    for root, _dirs, files in os.walk(path):
        for filename in files:
            m = re.match(r"(?i)^(D\d+)", filename)
            if m and ".txt" in filename.lower():
                doc_id = m.group(1).upper()  # e.g. D1
                with open(os.path.join(root, filename), "r",
                          encoding="utf-8", errors="replace") as f:
                    documents[doc_id] = f.read()
    return dict(sorted(documents.items(), key=lambda kv: doc_sort_key(kv[0])))


def build_variant(documents, tok_name, stem_name):
    tokenize = TOKENIZERS[tok_name]
    stem = STEMMERS[stem_name]

    # frequency of each term in each document
    doc_freqs = {}
    for doc_id, text in documents.items():
        terms = remove_stopwords(tokenize(text))
        terms = [stem(t) for t in terms]
        terms = [t for t in terms if t]
        doc_freqs[doc_id] = Counter(terms)

    N = len(documents)
    n_t = Counter()                      # number of docs containing each term
    for freqs in doc_freqs.values():
        n_t.update(freqs.keys())

    # weight(t,d) = freq / max_freq_in_d * log10(1 + N / n_t)
    rows = []                            # (doc, term, freq, weight)
    for doc_id, freqs in doc_freqs.items():
        max_freq = max(freqs.values()) if freqs else 1
        for term, freq in freqs.items():
            w = (freq / max_freq) * math.log10(1 + N / n_t[term])
            rows.append((doc_id, term, freq, round(w, 4)))

    suffix = f"{stem_name}_{tok_name}"

    # sorted views
    by_doc = sorted(rows, key=lambda r: (doc_sort_key(r[0]), r[1]))
    by_term = sorted(rows, key=lambda r: (r[1], doc_sort_key(r[0])))

    def write(name, lines):
        with open(os.path.join(OUTPUT_PATH, name), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

    # Exercise 1
    write(f"DocTerm_{suffix}.txt", [f"{d} {t}" for d, t, _, _ in by_doc])
    write(f"InvertedIndex_{suffix}.txt", [f"{t} {d}" for d, t, _, _ in by_term])
    # Exercise 2
    write(f"DocTermWeighted_{suffix}.txt",
          [f"{d} {t} {fr} {w}" for d, t, fr, w in by_doc])
    write(f"InvertedIndexWeighted_{suffix}.txt",
          [f"{t} {d} {fr} {w}" for d, t, fr, w in by_term])

    weights = [r[3] for r in rows]
    if weights:
        print(f"[{suffix}] terms: {len(n_t)} | entries: {len(rows)} | "
              f"weight min={min(weights)} max={max(weights)}")


def main():
    demo()

    print("\n\n######## COLLECTION ########")
    # look in ./collection first, then in the script's own folder
    documents = {}
    for folder in (COLLECTION_PATH, BASE):
        documents = read_collection(folder)
        if documents:
            print("Reading documents from:", folder)
            break
    print("Documents read:", list(documents.keys()))
    if not documents:
        print("\nNo documents found (expected D1.txt ... D6.txt).")
        print("Script folder:    ", BASE)
        print("Collection folder:", COLLECTION_PATH,
              "(exists)" if os.path.isdir(COLLECTION_PATH) else "(DOES NOT EXIST)")
        for folder in (COLLECTION_PATH, BASE):
            if os.path.isdir(folder):
                print("Files in", folder, ":", os.listdir(folder))
        return

    for tok_name in TOKENIZERS:
        for stem_name in STEMMERS:
            build_variant(documents, tok_name, stem_name)
    print(f"\nDone. Files are in: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

"""Every course-specific choice and parameter of the project, in one place.

Change a value here and run ``python run_experiments.py`` again: all tables,
rankings and plots are rebuilt from it.  The "source" noted on each line says
where the value comes from.
"""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "report" / "figures"
STOPWORDS_FILE = DATA_DIR / "stopwords_english.txt"  # NLTK English list (Lab 1)

# --- Preprocessing -----------------------------------------------------------
# Source: regular expression printed in the Lab 1 and Lab 2 sheets
# ("Tokenized the text using this specified regular expression").
TOKEN_REGEX_LAB_SHEET = (
    r"(?:[A-Za-z]\.)+"                  # abbreviations like D.Z.A.
    r"|[A-Za-z]+[\-@]\d+(?:\.\d+)?"     # words combined with numbers, e.g. data-1
    r"|\d+(?:[\.\,\-]\d+)*%?"           # numbers with separators / percentages
    r"|[A-Za-z]+"                       # simple words
)
# Variant used in the group's own lab1.py / lab2.py.  It reproduces the output
# printed in the Lab 1 sheet, which the regex above does not.  Only used for the
# sensitivity study (results/tokenizer_sensitivity.csv).
TOKEN_REGEX_LAB_CODE = (
    r"\.{3}"
    r"|(?:[A-Za-z]\.){2,}"
    r"|\d+(?:[.,]\d+)*[A-Za-z]*"
    r"|[A-Za-z]+"
)
TOKEN_REGEX = TOKEN_REGEX_LAB_SHEET

# --- Model parameters --------------------------------------------------------
LSI_K = 100                    # LAB 5
BM25_K1 = 1.2                  # LAB 5
BM25_B = 0.75                  # LAB 5
JM_LAMBDA = 0.2                # LAB 5; weight of the COLLECTION model (lab4 code)
DIRICHLET_MU_FACTOR = 0.3      # Lab 4 sheet: mu = 0.3 * average document length

# --- Evaluation --------------------------------------------------------------
# Precision, recall and F1 are set-based: the "retrieved set" is the top N.
RETRIEVED_CUTOFF = 20
PRECISION_KS = (5, 10)         # LAB 5
NDCG_CUTOFF = 20               # LAB 5
# "log2(i+1)": DCG = sum_i rel_i / log2(i+1)
# "classic"  : DCG = rel_1 + sum_{i>=2} rel_i / log2(i)
DCG_DISCOUNT = "log2(i+1)"
RECALL_LEVELS = tuple(i / 10 for i in range(11))   # 11-point interpolation
GAIN_BASELINE = "vsm"          # LAB 5 names no baseline; VSM is model no. 1
GAIN_QUERY_IDS = tuple(range(1, 11))               # LAB 5: queries I1 - I10

# Documents with exactly equal scores are ordered by a fixed random permutation.
# Ordering them by document ID would favour some queries, because MEDLINE's
# relevant documents are grouped in ID ranges.
TIE_BREAK_SEED = 42
SCORE_DECIMALS = 9             # scores equal to this precision count as tied

# --- Learning to Rank (pointwise) --------------------------------------------
LTR_FOLDS = 5
LTR_SEED = 42
# Fixed before looking at any result; never tuned on the test folds.
LTR_FOREST_PARAMS = {
    "n_estimators": 300,
    "min_samples_leaf": 5,
    "max_features": "sqrt",
}

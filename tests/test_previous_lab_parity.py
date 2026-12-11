"""The models reproduce the group's own Lab 1-4 code on the Lab collection D1-D6.

The files in ``fixtures/previous_labs`` are the original, unmodified lab
scripts.  Each test runs the original function and the new module with the same
tokenizer and the parameters used in that lab, and compares the numbers.
"""
import ast
import importlib.util
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from nltk.stem import LancasterStemmer, PorterStemmer

from src.indexing import Index
from src.models.bir import ClassicBIR
from src.models.bm25 import BM25
from src.models.extended_bir import ExtendedBIR
from src.models.language_models import (DirichletLanguageModel,
                                        JelinekMercerLanguageModel,
                                        LaplaceLanguageModel, MLELanguageModel)
from src.models.lsi import LatentSemanticIndexing
from src.models.vector_space import VectorSpaceModel
from src.preprocessing import Preprocessor, load_stopwords

LABS = Path(__file__).parent / "fixtures" / "previous_labs"
DOCS = {p.stem: p.read_text(encoding="utf-8", errors="replace")
        for p in sorted((LABS / "collection").glob("D*.txt"))}


def import_lab(filename):
    spec = importlib.util.spec_from_file_location(filename[:-3], LABS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.STOP = set(load_stopwords())
    return module


def lab_function(filename, name, namespace):
    """Compile one function of a lab script without running the script."""
    tree = ast.parse((LABS / filename).read_text(encoding="utf-8"))
    node = next(n for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"),
         namespace)
    return namespace[name]


lab3 = import_lab("lab3_lsi_probabilistic.py")
lab4 = import_lab("lab4_language_models.py")


@pytest.fixture(scope="module")
def index3():
    return Index(DOCS, Preprocessor(lab3.TOKEN_REGEX))


@pytest.fixture(scope="module")
def index4():
    return Index(DOCS, Preprocessor(lab4.TOKEN_REGEX))


def test_lab_collection_is_present():
    assert sorted(DOCS) == [f"D{i}" for i in range(1, 7)]


def test_lab1_tfidf_weights(tmp_path):
    lab_regex = __import__("src.config").config.TOKEN_REGEX_LAB_CODE
    preprocessor = Preprocessor(lab_regex)
    stop = load_stopwords()
    porter = PorterStemmer()
    namespace = {
        "Counter": Counter, "math": math, "os": os, "OUTPUT_PATH": str(tmp_path),
        "TOKENIZERS": {"regex": preprocessor.tokenize},
        "STEMMERS": {"Porter": porter.stem, "Lancaster": LancasterStemmer().stem},
        "remove_stopwords": lambda ts: [t for t in ts if t.lower() not in stop],
        "doc_sort_key": lambda d: int(d[1:]),
    }
    lab_function("lab1.py", "build_variant", namespace)(DOCS, "regex", "Porter")

    def read(path):
        rows = [line.split() for line in path.read_text(encoding="utf-8").splitlines()]
        return {(d, t): (int(f), float(w)) for d, t, f, w in rows}

    Index(DOCS, preprocessor).write_descriptor_files(tmp_path / "new")
    original = read(tmp_path / "DocTermWeighted_Porter_regex.txt")
    new = read(tmp_path / "new" / "DocTermWeighted.txt")
    assert original.keys() == new.keys()
    for key, (freq, weight) in original.items():
        assert new[key][0] == freq
        assert new[key][1] == pytest.approx(weight, abs=1e-4)


def test_lab2_cosine(index3):
    preprocessor = index3.preprocessor
    doc_term = {d: {} for d in DOCS}
    for term, postings in index3.inverted_index.items():
        for doc, entry in postings.items():
            doc_term[doc][term] = entry
    vsm_scores = lab_function("lab2.py", "vsm_scores",
                              {"preprocess": preprocessor, "math": math})
    model = VectorSpaceModel(index3)
    for query in lab3.QUERIES.values():
        _, results = vsm_scores(query, index3.doc_ids, doc_term)
        assert model.score(query) == pytest.approx(
            [results["Cosine"][d] for d in index3.doc_ids])


@pytest.mark.parametrize("qid", sorted(lab3.QUERIES))
def test_lab3_models(index3, qid):
    original = lab3.Index(DOCS)
    query = lab3.QUERIES[qid]
    relevant = frozenset(lab3.RELEVANT[qid])
    assert index3.vocabulary == original.vocab

    def same(new, old):
        assert new == pytest.approx(old, abs=1e-9)

    same(LatentSemanticIndexing(index3, k=3).score(query),
         lab3.lsi_scores(original, query, k=3))
    same(ClassicBIR(index3).score(query),
         lab3.classic_bir_scores(original, qid, query, learning=False))
    same(ClassicBIR(index3, True).score(query, relevant),
         lab3.classic_bir_scores(original, qid, query, learning=True))
    same(ExtendedBIR(index3).score(query),
         lab3.extended_bir_scores(original, qid, query, learning=False))
    same(ExtendedBIR(index3, True).score(query, relevant),
         lab3.extended_bir_scores(original, qid, query, learning=True))
    same(BM25(index3, k1=1.5, b=0.75).score(query),
         lab3.bm25_scores(original, query, k1=1.5, b=0.75))


@pytest.mark.parametrize("qid", sorted(lab4.QUERIES))
def test_lab4_language_models(index4, qid):
    original = lab4.Collection(DOCS)
    query = lab4.QUERIES[qid]
    terms, _ = original.query_terms(query)
    pairs = [
        (MLELanguageModel(index4), lab4.p_mle),
        (LaplaceLanguageModel(index4), lab4.p_laplace),
        (JelinekMercerLanguageModel(index4, lam=0.4), lab4.p_jelinek_mercer),
        (DirichletLanguageModel(index4, mu_factor=0.3), lab4.p_dirichlet),
    ]
    for model, probability in pairs:
        expected = [lab4.likelihood(original, d, terms, probability)
                    for d in index4.doc_ids]
        assert np.exp(model.score(query)) == pytest.approx(expected, rel=1e-9)

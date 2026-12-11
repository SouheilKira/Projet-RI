"""Each model on a toy collection (values worked out by hand) and on MEDLINE.

Toy collection (see conftest):  d1 = cat cat dog, d2 = dog bird,
d3 = fish fish fish cat.   N = 3, N_C = 9 tokens, |V| = 4, average length 3.
"""
from math import exp, log, log10, sqrt

import numpy as np
import pytest
from scipy.sparse.linalg import svds

from src.models import build_models, rank_scores
from src.models.bir import ClassicBIR, bir_weights
from src.models.bm25 import BM25
from src.models.extended_bir import ExtendedBIR
from src.models.language_models import (DirichletLanguageModel,
                                        JelinekMercerLanguageModel,
                                        LaplaceLanguageModel, MLELanguageModel)
from src.models.lsi import LatentSemanticIndexing
from src.models.vector_space import VectorSpaceModel

IDF2 = log10(1 + 3 / 2)     # term present in 2 documents (cat, dog)
IDF1 = log10(1 + 3 / 1)     # term present in 1 document (bird, fish)


def test_vsm(toy_index):
    scores = VectorSpaceModel(toy_index).score("cat dog")
    d1 = (IDF2 + IDF2 / 2) / (sqrt(IDF2 ** 2 + (IDF2 / 2) ** 2) * sqrt(2))
    d2 = IDF2 / (sqrt(IDF1 ** 2 + IDF2 ** 2) * sqrt(2))
    d3 = (IDF2 / 3) / (sqrt(IDF1 ** 2 + (IDF2 / 3) ** 2) * sqrt(2))
    assert scores == pytest.approx([d1, d2, d3])


def test_bir_weight_formulas():
    n, N, r, R = 4, 20, 3, 5
    without = bir_weights(np.array([n]), N)[0]
    assert without == pytest.approx(log10((N - n + 0.5) / (n + 0.5)))
    with_rel = bir_weights(np.array([n]), N, np.array([r]), R)[0]
    assert with_rel == pytest.approx(log10(
        ((r + 0.5) * (N - n - R + r + 0.5)) / ((R - r + 0.5) * (n - r + 0.5))))


def test_classic_and_extended_bir_without_relevance(toy_index):
    c_cat = log10((3 - 2 + 0.5) / (2 + 0.5))        # negative: cat is common
    c_fish = log10((3 - 1 + 0.5) / (1 + 0.5))
    classic = ClassicBIR(toy_index).score("cat fish")
    assert classic == pytest.approx([c_cat, 0, c_cat + c_fish])
    extended = ExtendedBIR(toy_index).score("cat fish")
    assert extended == pytest.approx(
        [c_cat * IDF2, 0, c_cat * IDF2 / 3 + c_fish * IDF1])


def test_classic_and_extended_bir_with_relevance(toy_index):
    relevant = frozenset({3})                         # R = 1, r_cat = 1
    c_cat = log10(((1 + 0.5) * (3 - 2 - 1 + 1 + 0.5)) / ((0 + 0.5) * (1 + 0.5)))
    c_fish = log10(((1 + 0.5) * (3 - 1 - 1 + 1 + 0.5)) / ((0 + 0.5) * (0 + 0.5)))
    classic = ClassicBIR(toy_index, True).score("cat fish", relevant)
    assert classic == pytest.approx([c_cat, 0, c_cat + c_fish])
    extended = ExtendedBIR(toy_index, True).score("cat fish", relevant)
    assert extended == pytest.approx(
        [c_cat * IDF2, 0, c_cat * IDF2 / 3 + c_fish * IDF1])


def test_bm25(toy_index):
    scores = BM25(toy_index, k1=1.2, b=0.75).score("fish dog")
    idf_fish, idf_dog = log10(2.5 / 1.5), log10(1.5 / 2.5)

    def part(tf, length, idf):
        return idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / 3))

    assert scores == pytest.approx(
        [part(1, 3, idf_dog), part(1, 2, idf_dog), part(3, 4, idf_fish)])


def test_language_models(toy_index):
    query = "cat dog"
    mle = MLELanguageModel(toy_index).score(query)
    assert mle[0] == pytest.approx(log(2 / 3 * 1 / 3))
    assert mle[1] == -np.inf and mle[2] == -np.inf

    laplace = LaplaceLanguageModel(toy_index).score(query)
    assert np.exp(laplace) == pytest.approx(
        [3 / 7 * 2 / 7, 1 / 6 * 2 / 6, 2 / 8 * 1 / 8])

    jm = JelinekMercerLanguageModel(toy_index, lam=0.2).score(query)
    p_cat, p_dog = 3 / 9, 2 / 9
    assert np.exp(jm[1]) == pytest.approx((0.2 * p_cat) * (0.8 / 2 + 0.2 * p_dog))

    dirichlet = DirichletLanguageModel(toy_index)
    assert dirichlet.mu == pytest.approx(0.3 * 3)
    assert np.exp(dirichlet.score(query)[0]) == pytest.approx(
        (2 + 0.9 * p_cat) / 3.9 * (1 + 0.9 * p_dog) / 3.9)


def test_query_term_repetitions_count_in_language_models(toy_index):
    model = JelinekMercerLanguageModel(toy_index)
    assert model.score("cat cat") == pytest.approx(2 * model.score("cat"))


def test_log_space_does_not_underflow(toy_index):
    scores = LaplaceLanguageModel(toy_index).score("cat " * 2000)
    assert np.all(np.isfinite(scores)) and exp(scores.max()) == 0.0


def test_mle_documents_with_zero_probability_are_not_retrieved(toy_index):
    assert [d for d, _ in MLELanguageModel(toy_index).rank("cat dog")] == [1]


def test_unknown_query_terms(toy_index):
    for model in build_models(toy_index).values():
        relevant = frozenset({1}) if model.uses_relevance else None
        assert model.rank("zebra giraffe", relevant) == []
    jm = JelinekMercerLanguageModel(toy_index)
    assert jm.score("cat zebra") == pytest.approx(jm.score("cat"))


def test_relevance_data_cannot_leak(toy_index):
    for model in build_models(toy_index).values():
        if model.uses_relevance:
            with pytest.raises(ValueError, match="needs relevance"):
                model.rank("cat")
        else:
            with pytest.raises(ValueError, match="must not receive"):
                model.rank("cat", frozenset({1}))


def test_ties_are_broken_the_same_way_every_time():
    ids = list(range(1, 51))
    first = rank_scores(ids, np.zeros(50))
    assert first == rank_scores(ids, np.zeros(50))
    assert [d for d, _ in first] != ids          # not simply document-ID order


@pytest.fixture(scope="module")
def medline_models(medline_index):
    return build_models(medline_index)


def test_there_are_eleven_models(medline_models):
    assert list(medline_models) == [
        "vsm", "lsi", "bir_norel", "bir_rel", "ext_bir_norel", "ext_bir_rel",
        "bm25", "lm_mle", "lm_laplace", "lm_jm", "lm_dirichlet"]


def test_every_model_returns_a_valid_ranking(medline_models, dataset):
    for model in medline_models.values():
        for query_id, text in dataset.queries.items():
            relevant = dataset.qrels[query_id] if model.uses_relevance else None
            ranking = model.rank(text, relevant)
            ids = [d for d, _ in ranking]
            scores = np.array([s for _, s in ranking])
            assert len(set(ids)) == len(ids) and set(ids) <= set(dataset.documents)
            assert np.all(np.isfinite(scores)) and np.all(np.diff(scores) <= 1e-9)
            if model.key != "lm_mle":
                assert len(ids) == 1033


def test_lsi_uses_100_dimensions_and_matches_a_second_svd(medline_models,
                                                           medline_index):
    lsi = medline_models["lsi"]
    assert lsi.k == 100 and lsi.doc_vectors.shape == (1033, 100)
    values = svds(medline_index.tfidf.T.tocsc(), k=100,
                  return_singular_vectors=False, random_state=0)
    assert np.sort(values)[::-1] == pytest.approx(lsi.singular_values, rel=1e-8)


def test_lsi_k_is_capped_to_the_rank(toy_index):
    assert LatentSemanticIndexing(toy_index, k=100).k == 3

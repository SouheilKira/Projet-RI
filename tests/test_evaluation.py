"""Every metric checked against values calculated by hand.

Example used below:  ranking = A B C D E F,  relevant = {A, C, F, G}  (R = 4)

    rank        1      2      3      4      5      6
    document    A      B      C      D      E      F
    relevant    yes    no     yes    no     no     yes
    precision   1/1    1/2    2/3    2/4    2/5    3/6
    recall      .25    .25    .50    .50    .50    .75
"""
import math
from math import log2

import numpy as np
import pytest

from src import evaluation as ev

RANKING = list("ABCDEF")
RELEVANT = set("ACFG")


def test_set_based_metrics():
    assert ev.precision(RANKING, RELEVANT) == pytest.approx(3 / 6)
    assert ev.recall(RANKING, RELEVANT) == pytest.approx(3 / 4)
    assert ev.f1_score(RANKING, RELEVANT) == pytest.approx(0.6)


def test_precision_at_k_and_r_precision():
    assert ev.precision_at_k(RANKING, RELEVANT, 5) == pytest.approx(2 / 5)
    assert ev.precision_at_k(RANKING, RELEVANT, 10) == pytest.approx(3 / 10)
    assert ev.r_precision(RANKING, RELEVANT) == pytest.approx(2 / 4)


def test_reciprocal_rank():
    assert ev.reciprocal_rank(RANKING, RELEVANT) == 1.0
    assert ev.reciprocal_rank(list("BDA"), RELEVANT) == pytest.approx(1 / 3)
    assert ev.reciprocal_rank(list("BD"), RELEVANT) == 0.0


def test_average_precision_counts_missing_documents_as_zero():
    assert ev.average_precision(RANKING, RELEVANT) == pytest.approx(
        (1 + 2 / 3 + 3 / 6 + 0) / 4)


def test_precision_recall_points():
    recall, precision = ev.precision_recall_points(RANKING, RELEVANT)
    assert recall == pytest.approx([.25, .25, .5, .5, .5, .75])
    assert precision == pytest.approx([1, 1 / 2, 2 / 3, 2 / 4, 2 / 5, 3 / 6])


def test_eleven_point_interpolation():
    values = ev.interpolated_precision(RANKING, RELEVANT)
    #                 0.0 0.1 0.2   0.3    0.4    0.5    0.6  0.7  0.8 0.9 1.0
    expected = [1, 1, 1, 2 / 3, 2 / 3, 2 / 3, 0.5, 0.5, 0, 0, 0]
    assert values == pytest.approx(expected)
    assert np.all(np.diff(values) <= 0)
    assert ev.interpolated_average_precision(RANKING, RELEVANT) == pytest.approx(
        sum(expected) / 11)


def test_dcg_and_ndcg_with_both_discounts():
    dcg = 1 / log2(2) + 1 / log2(4) + 1 / log2(7)
    ideal = sum(1 / log2(i + 1) for i in range(1, 5))
    assert ev.dcg_at_k(RANKING, RELEVANT, 20) == pytest.approx(dcg)
    assert ev.ndcg_at_k(RANKING, RELEVANT, 20) == pytest.approx(dcg / ideal)
    classic = 1 + 1 / log2(3) + 1 / log2(6)
    assert ev.dcg_at_k(RANKING, RELEVANT, 20, "classic") == pytest.approx(classic)
    with pytest.raises(ValueError):
        ev.dcg_at_k(RANKING, RELEVANT, 20, "other")


def test_ndcg_cutoff_and_perfect_ranking():
    assert ev.dcg_at_k(RANKING, RELEVANT, 2) == pytest.approx(1.0)
    assert ev.ndcg_at_k(list("ACFG"), RELEVANT) == pytest.approx(1.0)
    # more relevant documents than the cutoff: the ideal list is cut too
    assert ev.ndcg_at_k(list("AC"), RELEVANT, k=2) == pytest.approx(1.0)


def test_gain():
    assert ev.gain_percent(0.6, 0.5) == pytest.approx(20.0)
    assert ev.gain_percent(0.4, 0.5) == pytest.approx(-20.0)
    assert math.isnan(ev.gain_percent(0.4, 0.0))


def test_empty_ranking():
    result = ev.evaluate_query([], RELEVANT)
    assert all(value == 0 for value in result.values())


def test_query_without_relevant_documents_is_undefined_and_skipped():
    result = ev.evaluate_query(RANKING, set())
    assert all(math.isnan(value) for value in result.values())
    assert ev.mean_ignoring_nan([0.5, float("nan"), 1.0]) == pytest.approx(0.75)
    assert math.isnan(ev.mean_ignoring_nan([float("nan")]))


def test_cutoff_defines_the_retrieved_set():
    result = ev.evaluate_query(RANKING, RELEVANT, cutoff=2)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.25)
    assert result["average_precision"] == pytest.approx((1 + 2 / 3 + .5) / 4)


def test_duplicate_documents_are_rejected():
    with pytest.raises(ValueError):
        ev.evaluate_query(list("AAB"), RELEVANT)


def test_metrics_agree_with_scikit_learn(dataset, medline_index):
    """Independent cross-check of AP and nDCG on a real ranking."""
    from sklearn.metrics import average_precision_score, ndcg_score

    from src.models.bm25 import BM25
    model = BM25(medline_index)
    for query_id in (1, 2, 3):
        relevant = dataset.qrels[query_id]
        ranking = [doc for doc, _ in model.rank(dataset.queries[query_id])]
        labels = np.array([doc in relevant for doc in ranking], dtype=int)
        position_scores = np.arange(len(ranking), 0, -1)
        assert ev.average_precision(ranking, relevant) == pytest.approx(
            average_precision_score(labels, position_scores))
        assert ev.ndcg_at_k(ranking, relevant, 20) == pytest.approx(
            ndcg_score([labels], [position_scores], k=20))

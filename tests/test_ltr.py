import inspect

import numpy as np
import pytest

from src.ltr.features import FEATURE_NAMES, extract_features
from src.ltr.ranker import cross_validated_ranking, make_folds
from src.models import build_models

FAST = {"n_estimators": 8, "min_samples_leaf": 5, "max_features": "sqrt"}


@pytest.fixture(scope="module")
def features(medline_index, dataset):
    models = build_models(medline_index)
    return {q: extract_features(models, text) for q, text in dataset.queries.items()}


def test_feature_matrix(features):
    matrix = features[1]
    assert matrix.shape == (1033, len(FEATURE_NAMES))
    assert np.all(np.isfinite(matrix))
    scaled = [i for i, n in enumerate(FEATURE_NAMES) if n.endswith("_scaled")]
    assert matrix[:, scaled].min() >= 0 and matrix[:, scaled].max() <= 1


def test_features_cannot_see_the_judgments():
    assert list(inspect.signature(extract_features).parameters) == ["models", "query"]


def test_folds_partition_the_queries():
    folds = make_folds(range(1, 31), n_folds=5, seed=42)
    assert [len(f) for f in folds] == [6] * 5
    assert sorted(q for fold in folds for q in fold) == list(range(1, 31))
    assert folds == make_folds(range(1, 31), n_folds=5, seed=42)
    with pytest.raises(ValueError):
        make_folds(range(3), n_folds=5)


def test_a_query_is_never_ranked_using_its_own_judgments(features, dataset,
                                                         medline_index):
    """Replace the judgments of one fold by nonsense: the rankings of exactly
    those queries must not move at all."""
    ids = medline_index.doc_ids
    first = cross_validated_ranking(features, dataset.qrels, ids, params=FAST)
    held_out = first.folds[0]
    corrupted = dict(dataset.qrels)
    for query_id in held_out:
        corrupted[query_id] = frozenset(ids[-50:])
    second = cross_validated_ranking(features, corrupted, ids, params=FAST)
    for query_id in held_out:
        assert second.rankings[query_id] == first.rankings[query_id]
    other = first.folds[1][0]
    assert second.rankings[other] != first.rankings[other]


def test_rankings_are_complete_and_reproducible(features, dataset, medline_index):
    ids = medline_index.doc_ids
    first = cross_validated_ranking(features, dataset.qrels, ids, params=FAST)
    again = cross_validated_ranking(features, dataset.qrels, ids, params=FAST)
    assert first.rankings == again.rankings
    assert sorted(first.rankings) == list(range(1, 31))
    assert all(len({d for d, _ in r}) == 1033 for r in first.rankings.values())
    assert first.importances.shape == (5, len(FEATURE_NAMES))

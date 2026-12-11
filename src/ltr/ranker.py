"""Pointwise Learning to Rank with a Random Forest.

Each (query, document) pair is one training example with label 1 if MED.REL
judges the document relevant, else 0.  A regression forest predicts the label
and documents are ranked by the prediction.

Leakage protection: the queries are split into folds.  The model that ranks a
query is trained only on the queries of the *other* folds, so a query's own
judgments are never used to rank its documents.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .. import config
from ..models.base import rank_scores
from .features import FEATURE_NAMES


@dataclass
class LTRResult:
    rankings: dict[int, list]           # query id -> [(doc id, score)]
    folds: list[list[int]]              # held-out query ids of each fold
    importances: np.ndarray             # folds x features (impurity-based)
    feature_names: list[str]

    def fold_of(self, query_id: int) -> int:
        return next(i for i, fold in enumerate(self.folds, 1) if query_id in fold)


def make_folds(query_ids, n_folds: int = config.LTR_FOLDS,
               seed: int = config.LTR_SEED) -> list[list[int]]:
    """Random but reproducible partition of the queries."""
    ids = np.array(sorted(query_ids))
    if not 2 <= n_folds <= len(ids):
        raise ValueError("need 2 <= folds <= number of queries")
    shuffled = np.random.default_rng(seed).permutation(ids)
    return [sorted(int(q) for q in part) for part in np.array_split(shuffled, n_folds)]


def cross_validated_ranking(features: dict, qrels: dict, doc_ids: list,
                            n_folds: int = config.LTR_FOLDS,
                            seed: int = config.LTR_SEED,
                            params: dict | None = None) -> LTRResult:
    """Rank every query with a forest that has not seen that query.

    ``features``: query id -> (documents x features) matrix, rows in the order
    of ``doc_ids``.
    """
    params = config.LTR_FOREST_PARAMS if params is None else params
    folds = make_folds(features, n_folds, seed)
    rankings, importances = {}, []
    for held_out in folds:
        training = [q for q in sorted(features) if q not in held_out]
        x_train = np.vstack([features[q] for q in training])
        y_train = np.concatenate(
            [np.array([d in qrels[q] for d in doc_ids], dtype=float)
             for q in training])
        forest = RandomForestRegressor(random_state=seed, n_jobs=-1, **params)
        forest.fit(x_train, y_train)
        forest.set_params(n_jobs=1)                  # exact, repeatable sums
        importances.append(forest.feature_importances_)
        for query_id in held_out:
            rankings[query_id] = rank_scores(doc_ids,
                                             forest.predict(features[query_id]))
    return LTRResult(dict(sorted(rankings.items())), folds,
                     np.array(importances), list(FEATURE_NAMES))

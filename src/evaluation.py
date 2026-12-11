"""Evaluation metrics.  Each one is implemented here from its definition.

``ranking``  list of document ids, best first (only retrieved documents)
``relevant`` set of relevant document ids (from MED.REL)

Relevance is binary.  Metrics that divide by the number of relevant documents
are undefined (NaN) for a query without any, and NaN values are left out of
averages.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from . import config

NAN = float("nan")

# Metric key -> label, in the order used by every table
METRIC_LABELS = {
    "precision": f"Precision (top {config.RETRIEVED_CUTOFF})",
    "recall": f"Recall (top {config.RETRIEVED_CUTOFF})",
    "f1": f"F1 (top {config.RETRIEVED_CUTOFF})",
    "average_precision": "MAP",
    "interpolated_ap": "Interpolated MAP",
    "p_at_5": "P@5",
    "p_at_10": "P@10",
    "r_precision": "R-Precision",
    "reciprocal_rank": "MRR",
    "dcg": f"DCG@{config.NDCG_CUTOFF}",
    "ndcg": f"nDCG@{config.NDCG_CUTOFF}",
}
# Per query, MAP / interpolated MAP / MRR are called AP / interpolated AP / RR
QUERY_METRIC_LABELS = dict(METRIC_LABELS, average_precision="AP",
                           interpolated_ap="Interpolated AP", reciprocal_rank="RR")


def hits(ranking: Sequence, relevant: set) -> np.ndarray:
    """1 where the ranked document is relevant, else 0."""
    return np.array([1 if doc in relevant else 0 for doc in ranking], dtype=int)


def precision(retrieved: Sequence, relevant: set) -> float:
    """|relevant and retrieved| / |retrieved|  (0 if nothing is retrieved)."""
    if not relevant:
        return NAN
    return float(hits(retrieved, relevant).sum()) / len(retrieved) if retrieved else 0.0


def recall(retrieved: Sequence, relevant: set) -> float:
    """|relevant and retrieved| / |relevant|."""
    if not relevant:
        return NAN
    return float(hits(retrieved, relevant).sum()) / len(relevant)


def f1_score(retrieved: Sequence, relevant: set) -> float:
    """Harmonic mean of precision and recall."""
    p, r = precision(retrieved, relevant), recall(retrieved, relevant)
    if math.isnan(p) or math.isnan(r):
        return NAN
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def precision_at_k(ranking: Sequence, relevant: set, k: int) -> float:
    """Relevant documents in the first k positions, divided by k."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if not relevant:
        return NAN
    return float(hits(ranking[:k], relevant).sum()) / k


def r_precision(ranking: Sequence, relevant: set) -> float:
    """Precision at rank R, R = number of relevant documents."""
    return precision_at_k(ranking, relevant, len(relevant)) if relevant else NAN


def reciprocal_rank(ranking: Sequence, relevant: set) -> float:
    """1 / rank of the first relevant document (0 if none is retrieved)."""
    if not relevant:
        return NAN
    for position, doc in enumerate(ranking, start=1):
        if doc in relevant:
            return 1.0 / position
    return 0.0


def precision_recall_points(ranking: Sequence, relevant: set
                            ) -> tuple[np.ndarray, np.ndarray]:
    """(recall, precision) after each rank 1, 2, ..., len(ranking)."""
    if not relevant or not ranking:
        return np.array([]), np.array([])
    found = np.cumsum(hits(ranking, relevant))
    return found / len(relevant), found / np.arange(1, len(ranking) + 1)


def average_precision(ranking: Sequence, relevant: set) -> float:
    """(1/R) * sum of the precision at each rank holding a relevant document.

    Relevant documents that are not retrieved contribute 0.
    """
    if not relevant:
        return NAN
    if not ranking:
        return 0.0
    _, precisions = precision_recall_points(ranking, relevant)
    return float(precisions[hits(ranking, relevant) == 1].sum()) / len(relevant)


def interpolated_precision(ranking: Sequence, relevant: set,
                           levels: Sequence[float] = config.RECALL_LEVELS
                           ) -> np.ndarray:
    """p_interp(r) = highest precision reached at any recall >= r."""
    if not relevant:
        return np.full(len(levels), NAN)
    recalls, precisions = precision_recall_points(ranking, relevant)
    values = []
    for level in levels:
        reached = precisions[recalls >= level - 1e-12]
        values.append(float(reached.max()) if reached.size else 0.0)
    return np.array(values)


def interpolated_average_precision(ranking: Sequence, relevant: set) -> float:
    """Mean of the 11 interpolated precision values (recall 0.0, 0.1, ... 1.0)."""
    if not relevant:
        return NAN
    return float(interpolated_precision(ranking, relevant).mean())


def dcg_at_k(ranking: Sequence, relevant: set, k: int = config.NDCG_CUTOFF,
             discount: str = config.DCG_DISCOUNT) -> float:
    """Discounted cumulative gain of the first k documents (binary gains)."""
    gains = hits(ranking[:k], relevant)
    positions = np.arange(1, len(gains) + 1)
    if discount == "log2(i+1)":
        divisors = np.log2(positions + 1)
    elif discount == "classic":                   # rel_1 + sum rel_i / log2(i)
        divisors = np.where(positions == 1, 1.0, np.log2(np.maximum(positions, 2)))
    else:
        raise ValueError(f"Unknown DCG discount: {discount!r}")
    return float(np.sum(gains / divisors))


def ndcg_at_k(ranking: Sequence, relevant: set, k: int = config.NDCG_CUTOFF,
              discount: str = config.DCG_DISCOUNT) -> float:
    """DCG@k divided by the DCG@k of a perfect ranking."""
    if not relevant:
        return NAN
    ideal = list(relevant)                        # every position relevant
    return (dcg_at_k(ranking, relevant, k, discount)
            / dcg_at_k(ideal, relevant, k, discount))


def gain_percent(score: float, baseline: float) -> float:
    """Relative improvement over the baseline, in percent."""
    if baseline == 0 or math.isnan(baseline) or math.isnan(score):
        return NAN
    return (score - baseline) / baseline * 100.0


def evaluate_query(ranking: Sequence, relevant: set,
                   cutoff: int = config.RETRIEVED_CUTOFF) -> dict[str, float]:
    """All per-query metrics for one ranked list."""
    ranking = list(ranking)
    if len(set(ranking)) != len(ranking):
        raise ValueError("A ranking cannot contain the same document twice")
    retrieved = ranking[:cutoff]
    return {
        "precision": precision(retrieved, relevant),
        "recall": recall(retrieved, relevant),
        "f1": f1_score(retrieved, relevant),
        "average_precision": average_precision(ranking, relevant),
        "interpolated_ap": interpolated_average_precision(ranking, relevant),
        **{f"p_at_{k}": precision_at_k(ranking, relevant, k)
           for k in config.PRECISION_KS},
        "r_precision": r_precision(ranking, relevant),
        "reciprocal_rank": reciprocal_rank(ranking, relevant),
        "dcg": dcg_at_k(ranking, relevant) if relevant else NAN,
        "ndcg": ndcg_at_k(ranking, relevant),
    }


def mean_ignoring_nan(values: Sequence[float]) -> float:
    """Macro-average over queries, leaving out undefined values."""
    values = np.asarray(list(values), dtype=float)
    values = values[~np.isnan(values)]
    return float(values.mean()) if values.size else NAN

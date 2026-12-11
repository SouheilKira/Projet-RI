"""Query-document features for Learning to Rank.

No function here receives relevance judgments, so no feature can encode them.
The BIR scores are the "without relevance data" versions for the same reason.
"""
from __future__ import annotations

import numpy as np

from ..weighting import idf

# feature name -> model whose score it is
MODEL_FEATURES = {
    "vsm_cosine": "vsm",
    "bm25": "bm25",
    "lsi_cosine": "lsi",
    "lm_jelinek_mercer": "lm_jm",
    "lm_dirichlet": "lm_dirichlet",
    "lm_laplace": "lm_laplace",
    "bir": "bir_norel",
    "extended_bir": "ext_bir_norel",
}
RETRIEVAL_FEATURES = ["tfidf_sum", *MODEL_FEATURES]
OVERLAP_FEATURES = ["overlap_count", "overlap_ratio", "matched_idf",
                    "query_tf_sum", "doc_length", "query_length"]
FEATURE_NAMES = (RETRIEVAL_FEATURES + OVERLAP_FEATURES
                 + [f"{name}_scaled" for name in RETRIEVAL_FEATURES])


FEATURE_DECIMALS = 8


def min_max(values: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] within one query, so that queries are comparable."""
    low, high = values.min(), values.max()
    return (values - low) / (high - low) if high > low else np.zeros_like(values)


def extract_features(models: dict, query: str) -> np.ndarray:
    """Matrix (documents x features) for one query."""
    vsm = models["vsm"]
    index = vsm.index
    scores = {"tfidf_sum": vsm.inner_product(query)}
    for feature, key in MODEL_FEATURES.items():
        scores[feature] = np.nan_to_num(models[key].score(query), neginf=0.0)

    terms = vsm.query_terms(query)
    columns = vsm.unique_columns(query)
    presence = index.binary[:, columns]
    overlap = np.asarray(presence.sum(axis=1)).ravel()
    values = {
        **scores,
        "overlap_count": overlap,
        "overlap_ratio": overlap / max(len(set(terms)), 1),
        "matched_idf": np.asarray(
            presence @ idf(index.doc_freq[columns], index.n_docs)).ravel(),
        "query_tf_sum": np.asarray(index.tf[:, columns].sum(axis=1)).ravel(),
        "doc_length": index.doc_len,
        "query_length": np.full(index.n_docs, float(len(terms))),
    }
    for name in RETRIEVAL_FEATURES:
        values[f"{name}_scaled"] = min_max(scores[name])
    matrix = np.column_stack([values[name] for name in FEATURE_NAMES])
    # Maths libraries differ in the last bits (the LSI cosines, by about 1e-14),
    # which is enough to move a split of the forest.  Round that noise away so
    # that another computer trains the same trees.
    return np.round(matrix, FEATURE_DECIMALS)

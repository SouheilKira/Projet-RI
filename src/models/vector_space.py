"""Vector Space Model with cosine similarity (Lab 2).

Documents are TF-IDF vectors, the query is a binary vector:

    cos(q, d) = sum_{t in q} w(t,d) / ( ||d|| * sqrt(|q|) )

where |q| is the number of distinct query terms.
"""
from __future__ import annotations

import numpy as np

from .base import RetrievalModel


class VectorSpaceModel(RetrievalModel):
    key = "vsm"
    name = "Vector Space (cosine)"
    family = "Vector space"

    def __init__(self, index):
        super().__init__(index)
        self.doc_norms = np.sqrt(
            np.asarray(index.tfidf.multiply(index.tfidf).sum(axis=1)).ravel())

    def inner_product(self, query: str) -> np.ndarray:
        columns = self.unique_columns(query)
        return np.asarray(self.index.tfidf[:, columns].sum(axis=1)).ravel()

    def score(self, query, relevant=None):
        n_query_terms = len(set(self.query_terms(query)))
        if not len(self.unique_columns(query)):
            return self.nothing_retrieved()
        denominator = self.doc_norms * np.sqrt(n_query_terms)
        return np.divide(self.inner_product(query), denominator,
                         out=np.zeros(self.index.n_docs), where=denominator > 0)

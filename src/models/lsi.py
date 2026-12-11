"""Latent Semantic Indexing (Lab 3).

    W (terms x documents, TF-IDF) = U S V^T          (singular value decomposition)
    q_k = q^T U_k S_k^{-1}                           (binary query, projected)
    score(q, d_j) = cos(q_k, V_k[j])
"""
from __future__ import annotations

import numpy as np

from .. import config
from .base import RetrievalModel


class LatentSemanticIndexing(RetrievalModel):
    key = "lsi"
    family = "Latent semantic"

    def __init__(self, index, k: int = config.LSI_K):
        super().__init__(index)
        if k < 1:
            raise ValueError("LSI needs k >= 1")
        weights = index.tfidf.T.toarray()                    # terms x documents
        u, s, vt = np.linalg.svd(weights, full_matrices=False)
        rank = int(np.sum(s > s[0] * max(weights.shape) * np.finfo(float).eps))
        self.k = min(k, rank)
        self.term_vectors = u[:, :self.k].copy()             # U_k
        self.singular_values = s[:self.k].copy()             # S_k
        self.doc_vectors = vt[:self.k].T.copy()              # V_k, one row per doc
        self.doc_norms = np.linalg.norm(self.doc_vectors, axis=1)
        self.name = f"LSI (k={k})"

    def project(self, query: str) -> np.ndarray:
        """q_k = q^T U_k S_k^{-1} for a binary query vector q."""
        columns = self.unique_columns(query)
        return self.term_vectors[columns].sum(axis=0) / self.singular_values

    def score(self, query, relevant=None):
        q_k = self.project(query)
        denominator = np.linalg.norm(q_k) * self.doc_norms
        if not np.any(denominator > 0):
            return self.nothing_retrieved()
        return np.divide(self.doc_vectors @ q_k, denominator,
                         out=np.zeros(self.index.n_docs), where=denominator > 0)

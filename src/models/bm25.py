"""BM25 (formula of the Lab 3 implementation, LAB 5 parameters).

    idf_i = log10( (N - n_i + 0.5) / (n_i + 0.5) )
    RSV   = sum_i idf_i * tf (k1 + 1) / ( tf + k1 (1 - b + b * dl / avgdl) )

idf_i is negative for a term present in more than half of the documents.
"""
from __future__ import annotations

import numpy as np

from .. import config
from .base import RetrievalModel


class BM25(RetrievalModel):
    key = "bm25"
    family = "Probabilistic (BM25)"

    def __init__(self, index, k1: float = config.BM25_K1, b: float = config.BM25_B):
        super().__init__(index)
        self.k1, self.b = k1, b
        self.name = f"BM25 (k1={k1}, b={b})"
        self.length_norm = k1 * (1 - b + b * index.doc_len / index.avg_doc_len)

    def score(self, query, relevant=None):
        columns = self.unique_columns(query)
        if not len(columns):
            return self.nothing_retrieved()
        n_t = self.index.doc_freq[columns]
        idf = np.log10((self.index.n_docs - n_t + 0.5) / (n_t + 0.5))
        tf = self.index.tf[:, columns].toarray()
        denominator = tf + self.length_norm[:, None]
        saturation = np.divide(tf * (self.k1 + 1), denominator,
                               out=np.zeros_like(tf), where=denominator > 0)
        return saturation @ idf

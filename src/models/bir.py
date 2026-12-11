"""Classic Binary Independence Retrieval, smoothed formulas of Lab 3.

For a term i:   c_i = log10( p_i (1 - q_i) / ( q_i (1 - p_i) ) )

without relevance data    p_i = 0.5,                  q_i = (n_i + 0.5) / (N + 1)
with relevance data       p_i = (r_i + 0.5)/(R + 1),  q_i = (n_i - r_i + 0.5)/(N - R + 1)

N documents, n_i containing the term, R relevant documents, r_i relevant
documents containing the term.

    RSV(q, d) = sum of c_i over the query terms present in d
"""
from __future__ import annotations

import numpy as np

from .base import RetrievalModel


def bir_weights(doc_freq: np.ndarray, n_docs: int,
                rel_doc_freq: np.ndarray | None = None,
                n_relevant: int | None = None) -> np.ndarray:
    """The c_i weights; give ``rel_doc_freq`` (r_i) and ``n_relevant`` (R) to
    use relevance data."""
    doc_freq = np.asarray(doc_freq, dtype=float)
    if rel_doc_freq is None:
        p = np.full(doc_freq.shape, 0.5)
        q = (doc_freq + 0.5) / (n_docs + 1)
    else:
        rel_doc_freq = np.asarray(rel_doc_freq, dtype=float)
        p = (rel_doc_freq + 0.5) / (n_relevant + 1)
        q = (doc_freq - rel_doc_freq + 0.5) / (n_docs - n_relevant + 1)
    return np.log10(p * (1 - q) / (q * (1 - p)))


class ClassicBIR(RetrievalModel):
    family = "Probabilistic (BIR)"

    def __init__(self, index, with_relevance: bool = False):
        super().__init__(index)
        self.uses_relevance = with_relevance
        suffix = "rel" if with_relevance else "norel"
        self.key = f"bir_{suffix}"
        self.name = f"BIR ({'with' if with_relevance else 'without'} relevance)"

    def term_weights(self, columns: np.ndarray,
                     relevant: frozenset | None) -> np.ndarray:
        index = self.index
        if not self.uses_relevance:
            return bir_weights(index.doc_freq[columns], index.n_docs)
        rows = [index.row(doc) for doc in sorted(relevant)]
        rel_doc_freq = np.asarray(
            index.binary[rows][:, columns].sum(axis=0)).ravel()
        return bir_weights(index.doc_freq[columns], index.n_docs,
                           rel_doc_freq, len(rows))

    def document_matrix(self):
        """Document representation: presence / absence of the terms."""
        return self.index.binary

    def score(self, query, relevant=None):
        columns = self.unique_columns(query)
        if not len(columns):
            return self.nothing_retrieved()
        weights = self.term_weights(columns, relevant)
        return np.asarray(self.document_matrix()[:, columns] @ weights).ravel()

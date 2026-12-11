"""Term-weighting formulas shared by the index and the models."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def idf(doc_freq: np.ndarray, n_docs: int) -> np.ndarray:
    """Lab 1:  idf(t) = log10(1 + N / n_t)."""
    return np.log10(1.0 + n_docs / doc_freq)


def tfidf_matrix(tf: sparse.csr_matrix, doc_freq: np.ndarray) -> sparse.csr_matrix:
    """Lab 1:  w(t,d) = freq(t,d) / max_freq(d) * log10(1 + N / n_t).

    ``tf`` is the documents x terms matrix of raw frequencies.
    """
    n_docs = tf.shape[0]
    max_tf = tf.max(axis=1).toarray().ravel()
    max_tf[max_tf == 0] = 1.0                       # empty document
    normalise = sparse.diags(1.0 / max_tf)
    return sparse.csr_matrix(normalise @ tf @ sparse.diags(idf(doc_freq, n_docs)))

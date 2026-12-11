"""Extended BIR (Lab 3): TF-IDF document weights, binary query.

    RSV(q, d) = sum_i  q_i * w(i,d) * c_i

with the same c_i weights as the classic BIR (with or without relevance data).
"""
from __future__ import annotations

from .bir import ClassicBIR


class ExtendedBIR(ClassicBIR):
    def __init__(self, index, with_relevance: bool = False):
        super().__init__(index, with_relevance)
        suffix = "rel" if with_relevance else "norel"
        self.key = f"ext_bir_{suffix}"
        self.name = f"Extended BIR ({'with' if with_relevance else 'without'} relevance)"

    def document_matrix(self):
        return self.index.tfidf

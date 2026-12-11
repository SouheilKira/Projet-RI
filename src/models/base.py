"""Interface shared by all retrieval models.

A model turns a query into one score per document.  A score of -inf means "this
document is not retrieved" (zero probability under the unsmoothed language
model, or a query without any term in the vocabulary).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from .. import config
from ..indexing import Index


def tie_break_order(n_docs: int, seed: int = config.TIE_BREAK_SEED) -> np.ndarray:
    """Fixed random priority of each document, used only between equal scores."""
    return np.random.default_rng(seed).permutation(n_docs)


def rank_scores(doc_ids: list, scores: np.ndarray) -> list[tuple[int, float]]:
    """Sort by decreasing score and drop documents that are not retrieved."""
    scores = np.asarray(scores, dtype=float)
    priority = tie_break_order(len(doc_ids))
    order = np.lexsort((priority, -np.round(scores, config.SCORE_DECIMALS)))
    return [(doc_ids[i], float(scores[i])) for i in order if np.isfinite(scores[i])]


class RetrievalModel(ABC):
    key: str = ""                  # short identifier, used in file names
    name: str = ""                 # label shown in tables and in the UI
    family: str = ""
    uses_relevance: bool = False   # True only for the "with relevance data" models

    def __init__(self, index: Index):
        self.index = index

    def query_terms(self, query: str) -> list[str]:
        """Preprocessed query terms, repetitions kept."""
        return self.index.preprocessor(query)

    @abstractmethod
    def score(self, query: str, relevant: frozenset | None = None) -> np.ndarray:
        """One score per document, in the order of ``index.doc_ids``."""

    def rank(self, query: str, relevant: frozenset | None = None
             ) -> list[tuple[int, float]]:
        """Ranked list of ``(document id, score)``.

        ``relevant`` must be given for relevance-based models and must NOT be
        given to the others, so that judgments cannot leak into them.
        """
        if self.uses_relevance and relevant is None:
            raise ValueError(f"{self.name} needs relevance judgments")
        if not self.uses_relevance and relevant is not None:
            raise ValueError(f"{self.name} must not receive relevance judgments")
        return rank_scores(self.index.doc_ids, self.score(query, relevant))

    def unique_columns(self, query: str) -> np.ndarray:
        """Columns of the distinct query terms found in the vocabulary."""
        return self.index.columns(dict.fromkeys(self.query_terms(query)))

    def nothing_retrieved(self) -> np.ndarray:
        return np.full(self.index.n_docs, -np.inf)

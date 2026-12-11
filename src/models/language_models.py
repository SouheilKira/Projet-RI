"""Unigram query-likelihood language models (Lab 4), computed in log space.

    log P(q|d) = sum over the query tokens w of  log P(w|d)

MLE             P(w|d) = tf / N_d
Add-1           P(w|d) = (tf + 1) / (N_d + |V|)
Jelinek-Mercer  P(w|d) = (1 - lambda) tf / N_d + lambda cf / N_C
Dirichlet       P(w|d) = (tf + mu cf / N_C) / (N_d + mu),   mu = 0.3 * N_avg

Query tokens absent from the whole collection are ignored (P(w|C) = 0 would
give every document a zero probability), as in Lab 4.
"""
from __future__ import annotations

import numpy as np

from .. import config
from .base import RetrievalModel


class LanguageModel(RetrievalModel):
    family = "Language model"

    def term_probabilities(self, tf: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """P(w|d) as a documents x query-tokens array."""
        raise NotImplementedError

    def score(self, query, relevant=None):
        columns = self.index.columns(self.query_terms(query))   # repeats kept
        if not len(columns):
            return self.nothing_retrieved()
        tf = self.index.tf[:, columns].toarray()
        with np.errstate(divide="ignore"):                      # log 0 = -inf
            return np.log(self.term_probabilities(tf, columns)).sum(axis=1)

    def collection_probabilities(self, columns: np.ndarray) -> np.ndarray:
        return self.index.coll_freq[columns] / self.index.collection_len

    def maximum_likelihood(self, tf: np.ndarray) -> np.ndarray:
        lengths = self.index.doc_len[:, None]
        return np.divide(tf, lengths, out=np.zeros_like(tf), where=lengths > 0)


class MLELanguageModel(LanguageModel):
    key = "lm_mle"
    name = "LM - MLE"

    def term_probabilities(self, tf, columns):
        return self.maximum_likelihood(tf)


class LaplaceLanguageModel(LanguageModel):
    key = "lm_laplace"
    name = "LM - Add-1 (Laplace)"

    def term_probabilities(self, tf, columns):
        vocabulary_size = len(self.index.vocabulary)
        return (tf + 1) / (self.index.doc_len[:, None] + vocabulary_size)


class JelinekMercerLanguageModel(LanguageModel):
    key = "lm_jm"

    def __init__(self, index, lam: float = config.JM_LAMBDA):
        super().__init__(index)
        if not 0 <= lam <= 1:
            raise ValueError("lambda must be between 0 and 1")
        self.lam = lam
        self.name = f"LM - Jelinek-Mercer (λ={lam})"

    def term_probabilities(self, tf, columns):
        return ((1 - self.lam) * self.maximum_likelihood(tf)
                + self.lam * self.collection_probabilities(columns))


class DirichletLanguageModel(LanguageModel):
    key = "lm_dirichlet"
    name = "LM - Dirichlet"

    def __init__(self, index, mu_factor: float = config.DIRICHLET_MU_FACTOR):
        super().__init__(index)
        self.mu = mu_factor * index.avg_doc_len                 # mu = 0.3 N_avg

    def term_probabilities(self, tf, columns):
        return ((tf + self.mu * self.collection_probabilities(columns))
                / (self.index.doc_len[:, None] + self.mu))

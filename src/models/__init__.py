"""The 11 retrieval models of LAB 5, in the order of the assignment."""
from __future__ import annotations

from ..indexing import Index
from .base import RetrievalModel, rank_scores
from .bir import ClassicBIR
from .bm25 import BM25
from .extended_bir import ExtendedBIR
from .language_models import (DirichletLanguageModel, JelinekMercerLanguageModel,
                              LaplaceLanguageModel, MLELanguageModel)
from .lsi import LatentSemanticIndexing
from .vector_space import VectorSpaceModel

__all__ = ["RetrievalModel", "build_models", "rank_scores"]


def build_models(index: Index) -> dict[str, RetrievalModel]:
    """Instantiate every model on the same index: ``{model key: model}``."""
    models = [
        VectorSpaceModel(index),
        LatentSemanticIndexing(index),
        ClassicBIR(index, with_relevance=False),
        ClassicBIR(index, with_relevance=True),
        ExtendedBIR(index, with_relevance=False),
        ExtendedBIR(index, with_relevance=True),
        BM25(index),
        MLELanguageModel(index),
        LaplaceLanguageModel(index),
        JelinekMercerLanguageModel(index),
        DirichletLanguageModel(index),
    ]
    return {model.key: model for model in models}

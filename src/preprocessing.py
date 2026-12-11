"""The Lab 1 pipeline: regex tokenization -> stop words -> Porter stemming.

The same ``Preprocessor`` object is applied to documents and queries, for every
model.
"""
from __future__ import annotations

from pathlib import Path

from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer

from . import config


def load_stopwords(path: Path = config.STOPWORDS_FILE) -> frozenset[str]:
    """The NLTK English stop-word list, shipped with the project so that the
    results do not depend on the installed NLTK data version."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Stop-word list not found: {path}")
    return frozenset(path.read_text(encoding="utf-8").split())


class Preprocessor:
    def __init__(self, pattern: str = config.TOKEN_REGEX,
                 stopwords: frozenset[str] | None = None):
        self.pattern = pattern
        self.stopwords = load_stopwords() if stopwords is None else stopwords
        self._tokenizer = RegexpTokenizer(pattern)
        self._stemmer = PorterStemmer()
        self._stem_cache: dict[str, str] = {}

    def tokenize(self, text: str) -> list[str]:
        return self._tokenizer.tokenize(text)

    def remove_stopwords(self, tokens: list[str]) -> list[str]:
        return [t for t in tokens if t.lower() not in self.stopwords]

    def stem(self, token: str) -> str:
        stem = self._stem_cache.get(token)
        if stem is None:
            stem = self._stem_cache[token] = self._stemmer.stem(token)
        return stem

    def __call__(self, text: str) -> list[str]:
        """Index terms of ``text``, in order and with repetitions."""
        terms = (self.stem(t) for t in self.remove_stopwords(self.tokenize(text)))
        return [t for t in terms if t]

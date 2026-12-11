"""Document-term matrix, inverted index and collection statistics."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy import sparse

from .preprocessing import Preprocessor
from .weighting import tfidf_matrix


class Index:
    """Rows of the matrices follow ``doc_ids``, columns follow ``vocabulary``."""

    def __init__(self, documents: Mapping, preprocessor: Preprocessor):
        if not documents:
            raise ValueError("Cannot index an empty collection")
        self.preprocessor = preprocessor
        self.doc_ids = sorted(documents)
        self.n_docs = len(self.doc_ids)
        counts = [Counter(preprocessor(documents[d])) for d in self.doc_ids]

        self.vocabulary = sorted(set().union(*counts))
        if not self.vocabulary:
            raise ValueError("No index term left after preprocessing")
        self.term_to_col = {term: col for col, term in enumerate(self.vocabulary)}

        rows, cols, values = [], [], []
        for row, doc_counts in enumerate(counts):
            for term, freq in doc_counts.items():
                rows.append(row)
                cols.append(self.term_to_col[term])
                values.append(freq)
        shape = (self.n_docs, len(self.vocabulary))

        # Document-term matrices
        self.tf = sparse.csr_matrix((values, (rows, cols)), shape=shape, dtype=float)
        self.binary = self.tf.copy()
        self.binary.data[:] = 1.0

        # Collection statistics
        self.doc_freq = np.asarray(self.binary.sum(axis=0)).ravel()   # n_t
        self.coll_freq = np.asarray(self.tf.sum(axis=0)).ravel()      # cf(t, C)
        self.doc_len = np.asarray(self.tf.sum(axis=1)).ravel()        # N_d
        self.collection_len = float(self.doc_len.sum())               # N_C
        self.avg_doc_len = self.collection_len / self.n_docs          # N_avg

        self.tfidf = tfidf_matrix(self.tf, self.doc_freq)
        self._row_of = {doc: row for row, doc in enumerate(self.doc_ids)}

    def row(self, doc_id) -> int:
        return self._row_of[doc_id]

    def columns(self, terms) -> np.ndarray:
        """Column numbers of the terms that exist in the vocabulary."""
        return np.array([self.term_to_col[t] for t in terms if t in self.term_to_col],
                        dtype=int)

    @cached_property
    def inverted_index(self) -> dict[str, dict]:
        """``{term: {doc id: (frequency, tf-idf weight)}}``."""
        tf, weights = self.tf.tocsc(), self.tfidf.tocsc()
        tf.sort_indices()
        weights.sort_indices()
        index = {}
        for col, term in enumerate(self.vocabulary):
            span = slice(tf.indptr[col], tf.indptr[col + 1])
            index[term] = {
                self.doc_ids[row]: (int(freq), float(weight))
                for row, freq, weight in zip(
                    tf.indices[span], tf.data[span], weights.data[span])
            }
        return index

    def stats(self) -> dict:
        return {
            "documents": self.n_docs,
            "vocabulary_size": len(self.vocabulary),
            "postings": int(self.binary.nnz),
            "tokens": int(self.collection_len),
            "average_document_length": self.avg_doc_len,
        }

    def write_descriptor_files(self, folder: Path) -> None:
        """Lab 1 formats: '<doc> <term> <freq> <weight>' and the inverted file."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        postings = [(doc, term, freq, weight)
                    for term, docs in self.inverted_index.items()
                    for doc, (freq, weight) in docs.items()]
        with open(folder / "InvertedIndexWeighted.txt", "w",
                  encoding="utf-8", newline="\n") as out:
            for doc, term, freq, weight in postings:
                out.write(f"{term} {doc} {freq} {weight:.4f}\n")
        with open(folder / "DocTermWeighted.txt", "w",
                  encoding="utf-8", newline="\n") as out:
            for doc, term, freq, weight in sorted(postings, key=lambda p: (p[0], p[1])):
                out.write(f"{doc} {term} {freq} {weight:.4f}\n")

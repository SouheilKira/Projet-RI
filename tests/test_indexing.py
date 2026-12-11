from math import log10

import pytest


def test_term_frequencies_and_statistics(toy_index):
    assert toy_index.vocabulary == ["bird", "cat", "dog", "fish"]
    assert toy_index.tf.toarray().tolist() == [[0, 2, 1, 0], [1, 0, 1, 0], [0, 1, 0, 3]]
    assert toy_index.doc_freq.tolist() == [1, 2, 2, 1]
    assert toy_index.coll_freq.tolist() == [1, 3, 2, 3]
    assert toy_index.doc_len.tolist() == [3, 2, 4]
    assert toy_index.avg_doc_len == 3


def test_tfidf_follows_the_lab_formula(toy_index):
    weights = toy_index.tfidf.toarray()
    # d1: cat appears 2 times (the maximum), in 2 of the 3 documents
    assert weights[0, 1] == pytest.approx(2 / 2 * log10(1 + 3 / 2))
    assert weights[0, 2] == pytest.approx(1 / 2 * log10(1 + 3 / 2))
    # d3: fish is the most frequent term and appears in one document only
    assert weights[2, 3] == pytest.approx(log10(1 + 3 / 1))
    assert weights[2, 1] == pytest.approx(1 / 3 * log10(1 + 3 / 2))


def test_inverted_index(toy_index):
    assert list(toy_index.inverted_index["cat"]) == [1, 3]
    freq, weight = toy_index.inverted_index["fish"][3]
    assert freq == 3 and weight == pytest.approx(log10(4))


def test_inverted_index_matches_document_term_matrix(medline_index):
    index = medline_index
    assert sum(len(p) for p in index.inverted_index.values()) == index.binary.nnz
    col = index.term_to_col["lens"]
    rows = index.tf[:, col].nonzero()[0]
    assert list(index.inverted_index["lens"]) == [index.doc_ids[r] for r in rows]


def test_descriptor_files_use_lab1_format(toy_index, tmp_path):
    toy_index.write_descriptor_files(tmp_path)
    doc_term = (tmp_path / "DocTermWeighted.txt").read_text(encoding="utf-8").splitlines()
    assert doc_term[0] == f"1 cat 2 {log10(2.5):.4f}"
    inverted = (tmp_path / "InvertedIndexWeighted.txt").read_text(encoding="utf-8").splitlines()
    assert inverted[0] == f"bird 2 1 {log10(4):.4f}"

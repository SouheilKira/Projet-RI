import pytest

from src.data_loader import DataError, load_dataset, parse_qrels, parse_smart_file


def test_collection_sizes(dataset):
    assert len(dataset.documents) == 1033
    assert len(dataset.queries) == 30
    assert dataset.judgment_count == 696


def test_ids_are_preserved(dataset):
    assert sorted(dataset.documents) == list(range(1, 1034))
    assert sorted(dataset.queries) == list(range(1, 31))


def test_content_is_preserved(dataset):
    assert dataset.documents[1].startswith("correlation between maternal and fetal")
    assert dataset.queries[1] == "the crystalline lens in vertebrates, including humans."
    assert {13, 14, 15, 72} <= dataset.qrels[1]
    assert all(dataset.qrels.values())          # every query has judgments


def test_line_starting_with_a_dot_is_text_not_a_marker(tmp_path):
    path = tmp_path / "sample"
    path.write_text(".I 7\n.W\nfirst line\n. Wednesday .\n.I 9\n.W\nother\n", encoding="utf-8")
    assert parse_smart_file(path) == {7: "first line\n. Wednesday .", 9: "other"}


@pytest.mark.parametrize("content", ["no marker\n", ".W\ntext\n",
                                     ".I 1\n.W\na\n.I 1\n.W\nb\n", ""])
def test_malformed_records_are_rejected(tmp_path, content):
    path = tmp_path / "sample"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(DataError):
        parse_smart_file(path)


def test_qrels_ignore_non_relevant_lines(tmp_path):
    path = tmp_path / "rel"
    path.write_text("1 0 5 1\n1 0 6 0\n\n2 0 7 1\n", encoding="utf-8")
    assert parse_qrels(path) == {1: frozenset({5}), 2: frozenset({7})}
    path.write_text("1 5\n", encoding="utf-8")
    with pytest.raises(DataError):
        parse_qrels(path)


def test_missing_files_give_a_clear_error(tmp_path):
    with pytest.raises(DataError, match="MED.ALL"):
        load_dataset(tmp_path)
    with pytest.raises(DataError, match="folder not found"):
        load_dataset(tmp_path / "nowhere")


def test_alternative_query_file_name_and_unknown_ids(tmp_path):
    (tmp_path / "med.all").write_text(".I 1\n.W\nalpha\n", encoding="utf-8")
    (tmp_path / "med.que").write_text(".I 1\n.W\nalpha\n", encoding="utf-8")
    (tmp_path / "med.rel").write_text("1 0 1 1\n", encoding="utf-8")
    assert load_dataset(tmp_path).qrels == {1: frozenset({1})}
    (tmp_path / "med.rel").write_text("1 0 99 1\n", encoding="utf-8")
    with pytest.raises(DataError, match="unknown documents"):
        load_dataset(tmp_path)

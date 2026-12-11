from src import config
from src.preprocessing import Preprocessor

LAB_TEXT = ("In 2025, Dr. A.I. Research-Lab released GPT-5.0 with 1.75B parameters "
            "— costing $120.50M!It outperforms BERT, RoBERTa, etc... and "
            "supports 100+ languages.")


def test_lab_sheet_regex(preprocessor):
    assert preprocessor.tokenize(LAB_TEXT) == [
        "In", "2025", "Dr", "A.I.", "Research", "Lab", "released", "GPT-5.0",
        "with", "1.75", "B", "parameters", "costing", "120.50", "M", "It",
        "outperforms", "BERT", "RoBERTa", "etc", "and", "supports", "100",
        "languages"]


def test_group_lab_code_regex_is_available():
    tokens = Preprocessor(config.TOKEN_REGEX_LAB_CODE).tokenize(LAB_TEXT)
    assert "1.75B" in tokens and "..." in tokens and "GPT" in tokens


def test_stopwords_removed_before_porter_stemming(preprocessor):
    assert preprocessor("The levels of THE fatty acids were correlated") == [
        "level", "fatti", "acid", "correl"]


def test_stopword_list(preprocessor):
    assert {"the", "of", "and", "is"} <= preprocessor.stopwords
    assert "glucose" not in preprocessor.stopwords


def test_empty_text(preprocessor):
    assert preprocessor("") == []
    assert preprocessor("the of and .") == []

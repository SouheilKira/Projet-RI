import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import load_dataset          # noqa: E402
from src.indexing import Index                    # noqa: E402
from src.preprocessing import Preprocessor        # noqa: E402


@pytest.fixture(scope="session")
def preprocessor():
    return Preprocessor()


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()


@pytest.fixture(scope="session")
def medline_index(dataset, preprocessor):
    return Index(dataset.documents, preprocessor)


@pytest.fixture(scope="session")
def toy_index(preprocessor):
    """Three tiny documents whose statistics can be computed by hand."""
    documents = {
        1: "cat cat dog",
        2: "dog bird",
        3: "fish fish fish cat",
    }
    return Index(documents, preprocessor)

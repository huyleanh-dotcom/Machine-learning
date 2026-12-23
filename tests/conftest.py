import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.load_data import load_xy  # noqa: E402
from src.preprocessing.clean import stratified_split  # noqa: E402


@pytest.fixture(scope="session")
def data():
    return load_xy()


@pytest.fixture(scope="session")
def splits(data):
    return stratified_split(*data)

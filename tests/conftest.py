import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import data_dir  # noqa: E402


@pytest.fixture(scope="session")
def esc50():
    if not (data_dir() / "processed" / "esc50_16k.npy").exists():
        pytest.skip("run python -m src.data.prepare_data first")
    from src.data.esc50 import load_esc50
    return load_esc50()

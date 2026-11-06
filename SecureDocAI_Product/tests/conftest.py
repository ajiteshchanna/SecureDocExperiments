# SecureDocAI — Phase 1 test suite
# Tests are co-located under tests/unit/ and tests/integration/
# This conftest.py provides shared fixtures for all test levels.

import os
import tempfile
from pathlib import Path

import pytest

from securedocai.storage.paths import ProductPaths


@pytest.fixture
def temp_data_root(tmp_path: Path) -> Path:
    """A temporary directory used as the product data root in tests."""
    return tmp_path / "securedocai_test_data"


@pytest.fixture
def product_paths(temp_data_root: Path) -> ProductPaths:
    """A ProductPaths instance pointing at the temporary data root."""
    return ProductPaths(data_root=temp_data_root)


@pytest.fixture
def kb_id() -> str:
    """A stable fake KB UUID for test fixtures."""
    return "00000000-0000-0000-0000-000000000001"

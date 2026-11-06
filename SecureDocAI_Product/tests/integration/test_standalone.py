# placeholder — integration tests are added from Phase 3 onward.
# Phase 1 integration test: verify the installed product package is importable
# as a standalone unit (no research project on sys.path).

"""
Phase 1 Integration Tests — Standalone package behaviour.

These tests run after `pip install -e .` to confirm that:
- The securedocai package is installed correctly.
- It can be imported without any research project on sys.path.
- No heavy ML dependency is accidentally pulled in at import time.
"""

from __future__ import annotations

import sys


class TestStandalonePackage:
    def test_package_importable_as_installed(self) -> None:
        """The installed package exposes a version string."""
        import securedocai
        assert hasattr(securedocai, "__version__")

    def test_no_torch_imported_at_package_level(self) -> None:
        """
        Phase 1 must not pull in torch.

        torch is a heavy ML dependency added only when model phases are implemented.
        """
        import securedocai  # noqa: F401
        import securedocai.domain  # noqa: F401
        import securedocai.app  # noqa: F401
        import securedocai.storage  # noqa: F401
        import securedocai.jobs  # noqa: F401

        assert "torch" not in sys.modules, (
            "torch was imported as a side-effect of loading the securedocai package. "
            "Phase 1 must not depend on torch or any ML framework."
        )

    def test_no_transformers_imported_at_package_level(self) -> None:
        import securedocai  # noqa: F401
        assert "transformers" not in sys.modules, (
            "transformers was imported as a side-effect of loading the securedocai package."
        )

    def test_no_faiss_imported_at_package_level(self) -> None:
        import securedocai  # noqa: F401
        assert "faiss" not in sys.modules, (
            "faiss was imported as a side-effect of loading the securedocai package."
        )

    def test_no_sentence_transformers_imported_at_package_level(self) -> None:
        import securedocai  # noqa: F401
        assert "sentence_transformers" not in sys.modules, (
            "sentence_transformers was imported as a side-effect of loading the package."
        )

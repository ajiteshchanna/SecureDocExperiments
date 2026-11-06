"""
Phase 1 Unit Tests — Package imports and isolation.

Tests:
1. Product package imports successfully.
2. All public symbols are accessible from the package root.
3. Product code does NOT import research config.py.
4. Product code does NOT import experiment modules.
5. Product package works independently from the research runtime.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
from pathlib import Path
from types import ModuleType


# ---------------------------------------------------------------------------
# 1. Package import tests
# ---------------------------------------------------------------------------


class TestPackageImports:
    """The top-level securedocai package and all sub-packages must import cleanly."""

    def test_top_level_package_importable(self) -> None:
        import securedocai  # noqa: F401

        assert securedocai.__version__ == "0.1.0"

    def test_domain_package_importable(self) -> None:
        import securedocai.domain  # noqa: F401

    def test_domain_models_importable(self) -> None:
        from securedocai.domain import models  # noqa: F401

    def test_domain_errors_importable(self) -> None:
        from securedocai.domain import errors  # noqa: F401

    def test_app_package_importable(self) -> None:
        import securedocai.app  # noqa: F401

    def test_app_service_importable(self) -> None:
        from securedocai.app import service  # noqa: F401

    def test_storage_package_importable(self) -> None:
        import securedocai.storage  # noqa: F401

    def test_storage_paths_importable(self) -> None:
        from securedocai.storage import paths  # noqa: F401

    def test_jobs_package_importable(self) -> None:
        import securedocai.jobs  # noqa: F401

    def test_jobs_executor_importable(self) -> None:
        from securedocai.jobs import executor  # noqa: F401

    def test_jobs_progress_importable(self) -> None:
        from securedocai.jobs import progress  # noqa: F401

    def test_core_and_metadata_importable(self) -> None:
        from securedocai.core import knowledge_base  # noqa: F401
        from securedocai.storage import metadata_store, migrations  # noqa: F401


# ---------------------------------------------------------------------------
# 2. Research isolation tests
# ---------------------------------------------------------------------------


class TestResearchIsolation:
    """
    The product package must NEVER import from the research project.

    These tests inspect sys.modules after importing every securedocai module
    to ensure that:
    - The research config.py (which lives in E1/ root) was never loaded.
    - No 'backend' research module was imported.
    - No experiment-specific module was imported.
    """

    _FORBIDDEN_MODULE_NAMES = {
        "backend",
        "backend.rag_pipeline",
        "backend.vectorstore",
        "backend.embeddings",
        "backend.ingest",
        "backend.ocr",
        "backend.slm_handler",
        "backend.query_processor",
        "backend.qdrant_manager",
        "evaluation",
        "finetuning",
        "ebcs_tester",
    }

    def _get_securedocai_modules(self) -> list[str]:
        """Return all sys.modules keys that belong to the product package."""
        return [k for k in sys.modules if k == "securedocai" or k.startswith("securedocai.")]

    def test_no_research_backend_in_sys_modules(self) -> None:
        """After importing the product, no research 'backend' module should be loaded."""
        # Import everything product-side
        import securedocai
        import securedocai.domain
        import securedocai.app
        import securedocai.storage
        import securedocai.jobs

        for forbidden in self._FORBIDDEN_MODULE_NAMES:
            assert forbidden not in sys.modules, (
                f"Research module '{forbidden}' was found in sys.modules after "
                "importing the product package. The product must NOT import research code."
            )

    def test_research_config_not_imported_via_product_modules(self) -> None:
        """
        The research config.py must not be imported by any product module.

        We detect it by looking for a module named 'config' whose __file__
        resolves to the E1 root (not inside SecureDocAI_Product/).

        The path logic is:
          - research_root = parents[3] of this test file = D:/SLM_PROJECT/E1
          - product_root  = research_root / SecureDocAI_Product

        A 'config' module is the research config if its __file__ is UNDER
        research_root but NOT under product_root.
        If __file__ is inside product_root (or under the product src tree),
        it is acceptable — though in practice no product module is named 'config'.
        """
        import securedocai
        import securedocai.domain
        import securedocai.app
        import securedocai.storage
        import securedocai.jobs

        research_root = Path(__file__).resolve().parents[3]  # D:/SLM_PROJECT/E1
        product_root = research_root / "SecureDocAI_Product"

        config_mod: ModuleType | None = sys.modules.get("config")
        if config_mod is not None and hasattr(config_mod, "__file__") and config_mod.__file__:
            config_path = Path(config_mod.__file__).resolve()
            # The module is the research config if it lives under E1/ root
            # BUT NOT under the product directory.
            # Both conditions must hold for it to be a violation.
            is_under_research_root = research_root in config_path.parents
            is_under_product_root = product_root in config_path.parents
            assert not (is_under_research_root and not is_under_product_root), (
                f"The research config.py at {config_path} was imported by the "
                "product. This is a product isolation violation."
            )

    def test_no_experiment_dict_symbol_in_product_modules(self) -> None:
        """
        None of the product modules should expose 'EXPERIMENTS' or
        'EXPERIMENT_MODE' — those are research-only symbols.
        """
        import securedocai
        import securedocai.domain.models as m
        import securedocai.domain.errors as e
        import securedocai.app.service as s
        import securedocai.storage.paths as p
        import securedocai.jobs.executor as je
        import securedocai.jobs.progress as jp
        import securedocai.core.knowledge_base as kb
        import securedocai.storage.metadata_store as ms
        import securedocai.storage.migrations as mig

        for mod in (m, e, s, p, je, jp, kb, ms, mig):
            assert not hasattr(mod, "EXPERIMENTS"), (
                f"Module {mod.__name__} exposes 'EXPERIMENTS'. "
                "Research experiment dictionaries must not appear in product code."
            )
            assert not hasattr(mod, "EXPERIMENT_MODE"), (
                f"Module {mod.__name__} exposes 'EXPERIMENT_MODE'. "
                "Research experiment flags must not appear in product code."
            )

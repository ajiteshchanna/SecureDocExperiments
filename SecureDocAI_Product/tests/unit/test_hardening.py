"""
Phase-7 Hardening Tests — Dependency, Runtime, and Model-Cache Hardening.

This module covers the hardening items added in the dependency/runtime
hardening pass.  Tests are deliberately behavioural; source-string inspection
is only used where that IS the correct product contract (e.g. verifying that
no E1 path is referenced at runtime).

Test inventory
--------------
1.  Configuration imports without any .env file present.
2.  Product-owned model-cache path resolution (ProductPaths.model_dir).
3.  Model names with '/' are flattened correctly.
4.  embedding_model_dir and reranker_model_dir are under model_cache_root.
5.  Model path configuration: EmbeddingService accepts explicit model_path.
6.  Model path configuration: BGEReranker accepts explicit model_path.
7.  No E1 runtime imports after loading all product modules.
8.  No E1 filesystem references in ProductPaths defaults.
9.  Configuration works without .env (no dotenv dependency).
10. Model-loading with a missing directory produces ModelNotAvailableError.
11. No automatic model download triggered (local_files_only enforced).
12. rank-bm25 is not imported anywhere in the product (product has own BM25).
13. Ingestion TXT pipeline still works (regression guard).
14. BM25 build-search-reload cycle still works (regression guard).
15. pyproject.toml lists no rank-bm25 dependency.
16. Ingestion optional deps are present in pyproject.toml.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Project root for reading pyproject.toml
# test file: tests/unit/test_hardening.py
#   parents[0] = tests/unit
#   parents[1] = tests
#   parents[2] = SecureDocAI_Product  <-- product root
#   parents[3] = E1 (research root)
# ---------------------------------------------------------------------------
_PRODUCT_ROOT = Path(__file__).resolve().parents[2]
_PYPROJECT = _PRODUCT_ROOT / "pyproject.toml"


# ===========================================================================
# 1 — Configuration imports without .env
# ===========================================================================


class TestConfigurationWithoutDotenv:
    """The product configuration layer must never require a .env file."""

    def test_product_settings_from_env_requires_no_dotenv(self) -> None:
        """ProductSettings.from_env() must work with a bare environment."""
        # Ensure python-dotenv is not installed / loaded silently
        import securedocai.config as cfg

        settings = cfg.ProductSettings.from_env()
        assert settings.log_level == "INFO"
        assert settings.ollama_base_url.startswith("http")
        assert 1 <= settings.worker_count <= 16

    def test_product_settings_default_construction(self) -> None:
        from securedocai.config import ProductSettings

        s = ProductSettings()
        s.validate()  # must not raise

    def test_dotenv_module_not_in_sys_modules_after_config_import(self) -> None:
        """Importing the product config must NOT cause python-dotenv to load."""
        import securedocai.config  # noqa: F401

        assert "dotenv" not in sys.modules, (
            "python-dotenv was loaded by the product config. "
            "The product must not depend on .env files."
        )


# ===========================================================================
# 2–4 — Product-owned model-cache path resolution
# ===========================================================================


class TestModelCachePathResolution:
    """ProductPaths must resolve stable, product-owned model cache directories."""

    def test_model_dir_is_under_model_cache_root(self, tmp_path: Path) -> None:
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths(data_root=tmp_path)
        result = paths.model_dir("some-model")
        assert result.is_relative_to(paths.model_cache_root)

    def test_model_dir_slash_is_flattened_to_double_dash(self, tmp_path: Path) -> None:
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths(data_root=tmp_path)
        result = paths.model_dir("sentence-transformers/all-MiniLM-L6-v2")
        assert result.name == "sentence-transformers--all-MiniLM-L6-v2"
        assert "/" not in result.name

    def test_model_dir_does_not_create_directory(self, tmp_path: Path) -> None:
        """model_dir() must be a pure path computation — no side effects."""
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths(data_root=tmp_path)
        result = paths.model_dir("my-model")
        assert not result.exists()

    def test_embedding_model_dir_is_under_model_cache_root(self, tmp_path: Path) -> None:
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths(data_root=tmp_path)
        assert paths.embedding_model_dir.is_relative_to(paths.model_cache_root)

    def test_reranker_model_dir_is_under_model_cache_root(self, tmp_path: Path) -> None:
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths(data_root=tmp_path)
        assert paths.reranker_model_dir.is_relative_to(paths.model_cache_root)

    def test_embedding_and_reranker_dirs_are_distinct(self, tmp_path: Path) -> None:
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths(data_root=tmp_path)
        assert paths.embedding_model_dir != paths.reranker_model_dir

    def test_two_different_data_roots_produce_different_model_paths(
        self, tmp_path: Path
    ) -> None:
        from securedocai.storage.paths import ProductPaths

        paths_a = ProductPaths(data_root=tmp_path / "a")
        paths_b = ProductPaths(data_root=tmp_path / "b")
        assert paths_a.embedding_model_dir != paths_b.embedding_model_dir


# ===========================================================================
# 5–6 — Model path configuration: EmbeddingService and BGEReranker
# ===========================================================================


class TestModelPathConfiguration:
    """EmbeddingService and BGEReranker must accept an explicit model_path."""

    def test_embedding_service_accepts_model_path_parameter(self, tmp_path: Path) -> None:
        from securedocai.retrieval.embeddings import EmbeddingService

        model_dir = tmp_path / "embedding-model"
        svc = EmbeddingService(model_path=model_dir)
        assert svc._model_path == model_dir  # noqa: SLF001

    def test_bge_reranker_accepts_model_path_parameter(self, tmp_path: Path) -> None:
        from securedocai.retrieval.reranker import BGEReranker

        model_dir = tmp_path / "reranker-model"
        reranker = BGEReranker(model_path=model_dir)
        assert reranker._model_path == model_dir  # noqa: SLF001

    def test_embedding_service_default_model_path_is_none(self) -> None:
        from securedocai.retrieval.embeddings import EmbeddingService

        svc = EmbeddingService()
        assert svc._model_path is None  # noqa: SLF001

    def test_bge_reranker_default_model_path_is_none(self) -> None:
        from securedocai.retrieval.reranker import BGEReranker

        reranker = BGEReranker()
        assert reranker._model_path is None  # noqa: SLF001

    def test_retrieval_service_wires_product_owned_model_paths(self, tmp_path: Path) -> None:
        from securedocai.retrieval import service as retrieval_service
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths(data_root=tmp_path)
        embedding = MagicMock()
        reranker = MagicMock()

        with (
            patch.object(
                retrieval_service, "EmbeddingService", return_value=embedding
            ) as make_embedding,
            patch.object(
                retrieval_service, "BGEReranker", return_value=reranker
            ) as make_reranker,
        ):
            retrieval_service.ProductRetrievalService(paths)

        make_embedding.assert_called_once_with(model_path=paths.embedding_model_dir)
        make_reranker.assert_called_once_with(model_path=paths.reranker_model_dir)

    def test_retrieval_service_preserves_injected_model_services(self, tmp_path: Path) -> None:
        from securedocai.retrieval.service import ProductRetrievalService
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths(data_root=tmp_path)
        embedding = MagicMock()
        reranker = MagicMock()

        service = ProductRetrievalService(paths, embeddings=embedding, reranker=reranker)

        assert service.embeddings is embedding
        assert service.reranker is reranker


# ===========================================================================
# 7 — No E1 runtime imports after loading all product modules
# ===========================================================================


class TestNoE1RuntimeImports:
    """No product module may import from the E1 research tree at runtime."""

    _E1_RESEARCH_MODULES = {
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

    def test_loading_product_modules_does_not_import_e1_research(self) -> None:
        import securedocai  # noqa: F401
        import securedocai.app  # noqa: F401
        import securedocai.config  # noqa: F401
        import securedocai.domain  # noqa: F401
        import securedocai.generation  # noqa: F401
        import securedocai.ingestion  # noqa: F401
        import securedocai.jobs  # noqa: F401
        import securedocai.retrieval  # noqa: F401
        import securedocai.storage  # noqa: F401

        for module_name in self._E1_RESEARCH_MODULES:
            assert module_name not in sys.modules, (
                f"E1 research module '{module_name}' is in sys.modules after "
                "importing the product package. Product isolation violated."
            )

    def test_e1_config_not_in_sys_modules(self) -> None:
        import securedocai.config  # noqa: F401

        # test file parents: [0]=unit [1]=tests [2]=SecureDocAI_Product [3]=E1
        research_root = Path(__file__).resolve().parents[3]   # D:/SLM_PROJECT/E1
        product_root = _PRODUCT_ROOT                           # SecureDocAI_Product

        config_mod = sys.modules.get("config")
        if config_mod is not None and getattr(config_mod, "__file__", None):
            config_path = Path(config_mod.__file__).resolve()  # type: ignore[arg-type]
            is_under_research = research_root in config_path.parents
            is_under_product = product_root in config_path.parents
            assert not (is_under_research and not is_under_product), (
                f"Research config.py at {config_path} was loaded by the product."
            )


# ===========================================================================
# 8 — No E1 filesystem references in ProductPaths defaults
# ===========================================================================


class TestNoE1FilesystemReferences:
    """ProductPaths defaults must not reference the E1 research directory."""

    def test_default_data_root_is_not_under_e1(self) -> None:
        import os

        # Temporarily unset the data-root override if set (for clean test)
        env_backup = os.environ.pop("SECUREDOCAI_DATA_ROOT", None)
        try:
            from securedocai.storage.paths import ProductPaths

            paths = ProductPaths()
            root_str = str(paths.data_root).lower().replace("\\", "/")
            assert "/slm_project/e1" not in root_str, (
                f"Default data_root {paths.data_root} references the E1 research tree."
            )
        finally:
            if env_backup is not None:
                os.environ["SECUREDOCAI_DATA_ROOT"] = env_backup

    def test_model_cache_root_is_not_under_e1(self) -> None:
        import os

        env_backup = os.environ.pop("SECUREDOCAI_DATA_ROOT", None)
        try:
            from securedocai.storage.paths import ProductPaths

            paths = ProductPaths()
            root_str = str(paths.model_cache_root).lower().replace("\\", "/")
            assert "/slm_project/e1" not in root_str, (
                f"Default model_cache_root {paths.model_cache_root} references E1."
            )
        finally:
            if env_backup is not None:
                os.environ["SECUREDOCAI_DATA_ROOT"] = env_backup

    def test_config_rejects_e1_data_path_as_data_root(self) -> None:
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        # Simulate a path that resolves into SLM_PROJECT/E1/data
        fake_e1_path = Path("D:/SLM_PROJECT/E1/data/some_dir")
        with pytest.raises(ConfigurationError, match="E1 research"):
            ProductSettings(data_root=fake_e1_path).validate()


# ===========================================================================
# 10 — Missing model directory produces clear typed error
# ===========================================================================


class TestMissingModelDirectoryError:
    """Model loading with a missing local directory must raise ModelNotAvailableError."""

    def test_embedding_service_raises_model_not_available_for_missing_path(
        self, tmp_path: Path
    ) -> None:
        from securedocai.domain.errors import ModelNotAvailableError
        from securedocai.retrieval.embeddings import EmbeddingService

        missing = tmp_path / "nonexistent-embedding-model"
        svc = EmbeddingService(model_path=missing)

        with pytest.raises(ModelNotAvailableError, match="missing"):
            svc.load()

    def test_bge_reranker_raises_model_not_available_for_missing_path(
        self, tmp_path: Path
    ) -> None:
        from securedocai.domain.errors import ModelNotAvailableError
        from securedocai.retrieval.reranker import BGEReranker

        missing = tmp_path / "nonexistent-reranker-model"
        reranker = BGEReranker(model_path=missing)

        with pytest.raises(ModelNotAvailableError, match="missing"):
            reranker.load()

    def test_model_not_available_error_has_correct_code(self) -> None:
        from securedocai.domain.errors import ModelNotAvailableError

        err = ModelNotAvailableError("my-model")
        assert err.error_code == "MODEL_NOT_AVAILABLE"
        assert "my-model" in err.message
        assert "local cache" in err.message or "provision" in err.message


# ===========================================================================
# 11 — No automatic model download (local_files_only enforced)
# ===========================================================================


class TestNoAutomaticModelDownload:
    """Model loading must never trigger a network download."""

    def test_embedding_service_uses_local_files_only(self) -> None:
        """Verify that SentenceTransformer is always called with local_files_only=True."""
        from securedocai.retrieval.embeddings import EmbeddingService

        svc = EmbeddingService()

        mock_model = MagicMock()
        captured_kwargs: dict = {}

        def fake_sentence_transformer(location: object, **kwargs: object) -> MagicMock:
            captured_kwargs.update(kwargs)
            return mock_model

        with patch.dict(
            sys.modules,
            {"sentence_transformers": MagicMock(SentenceTransformer=fake_sentence_transformer)},
        ):
            svc._model = None  # reset so load() runs  # noqa: SLF001
            try:
                svc.load()
            except Exception:
                pass  # the mock may fail; we only care about the kwargs

        assert captured_kwargs.get("local_files_only") is True, (
            "EmbeddingService must pass local_files_only=True to SentenceTransformer."
        )

    def test_bge_reranker_uses_local_files_only(self) -> None:
        """Verify that CrossEncoder is always called with local_files_only=True."""
        from securedocai.retrieval.reranker import BGEReranker

        reranker = BGEReranker()
        captured_kwargs: dict = {}

        def fake_cross_encoder(location: object, **kwargs: object) -> MagicMock:
            captured_kwargs.update(kwargs)
            return MagicMock()

        with patch.dict(
            sys.modules,
            {"sentence_transformers": MagicMock(CrossEncoder=fake_cross_encoder)},
        ):
            reranker._model = None  # noqa: SLF001
            try:
                reranker.load()
            except Exception:
                pass

        assert captured_kwargs.get("local_files_only") is True, (
            "BGEReranker must pass local_files_only=True to CrossEncoder."
        )


# ===========================================================================
# 12 — rank-bm25 is not imported anywhere in the product
# ===========================================================================


class TestRankBm25NotUsed:
    """The product uses its own BM25; rank-bm25 must not be imported."""

    def test_rank_bm25_not_in_sys_modules_after_product_import(self) -> None:
        import securedocai.retrieval.bm25_store  # noqa: F401

        assert "rank_bm25" not in sys.modules, (
            "rank_bm25 (rank-bm25) was imported after loading securedocai.retrieval.bm25_store. "
            "The product uses its own BM25 implementation and must not import rank-bm25."
        )

    def test_pyproject_toml_does_not_list_rank_bm25(self) -> None:
        """rank-bm25 must not appear in any dependency VALUE in pyproject.toml.

        Note: comments in the file may mention rank-bm25 to document the removal
        decision.  This test inspects parsed dependency lists, not raw file text,
        so intentional documentation comments do not trigger a false failure.
        """
        with _PYPROJECT.open("rb") as fh:
            data = tomllib.load(fh)
        optional = data.get("project", {}).get("optional-dependencies", {})
        core = data.get("project", {}).get("dependencies", [])
        all_deps: list[str] = list(core)
        for deps in optional.values():
            all_deps.extend(deps)
        for dep in all_deps:
            assert "rank-bm25" not in dep.lower(), (
                f"rank-bm25 is listed as a dependency value: {dep!r}. "
                "The product uses its own BM25 implementation and must not import rank-bm25."
            )


# ===========================================================================
# 13 — Ingestion TXT pipeline regression guard
# ===========================================================================


def test_ingestion_txt_pipeline_still_functional(tmp_path: Path) -> None:
    """Core TXT ingestion must work after hardening changes."""
    from securedocai.core.knowledge_base import KnowledgeBaseService
    from securedocai.domain.models import DocumentStatus
    from securedocai.ingestion.service import ProductIngestionService
    from securedocai.storage.paths import ProductPaths

    paths = ProductPaths(data_root=tmp_path / "data")
    kb = KnowledgeBaseService(paths).create("Hardening Test KB")

    source = tmp_path / "sample.txt"
    source.write_text("Article 21. Every citizen has the right to liberty. " * 30, encoding="utf-8")

    service = ProductIngestionService(paths)
    docs = service.ingest(kb.kb_id, [source])

    assert len(docs) == 1
    assert docs[0].status is DocumentStatus.READY
    assert docs[0].chunk_count and docs[0].chunk_count >= 1


# ===========================================================================
# 14 — BM25 build-search-reload cycle regression guard
# ===========================================================================


def test_bm25_build_search_reload_cycle(tmp_path: Path) -> None:
    """The product BM25 (no rank-bm25 dependency) must build, search, and reload."""
    from securedocai.domain.models import Chunk, ExtractionMethod
    from securedocai.retrieval.bm25_store import BM25Store
    from securedocai.storage.paths import ProductPaths

    paths = ProductPaths(data_root=tmp_path)
    store = BM25Store(paths)

    chunks = [
        Chunk(
            chunk_id="c1",
            document_id="d1",
            kb_id="kb-hardening",
            text="Article 42 provides the right to free legal aid in civil matters.",
            source="constitution.txt",
            page=1,
            extraction_method=ExtractionMethod.TEXT,
            start_index=0,
        ),
        Chunk(
            chunk_id="c2",
            document_id="d1",
            kb_id="kb-hardening",
            text="Section 5 deals with enforcement mechanisms for constitutional rights.",
            source="constitution.txt",
            page=2,
            extraction_method=ExtractionMethod.TEXT,
            start_index=0,
        ),
    ]
    fp = "test-fingerprint-abc123"
    store.build("kb-hardening", chunks, fp)

    reloaded = BM25Store(paths)
    reloaded.load("kb-hardening", chunks, fp)
    hits = reloaded.search("Article 42 legal aid")

    assert hits, "BM25 search returned no results"
    assert hits[0].chunk.chunk_id == "c1"
    assert hits[0].score > 0


# ===========================================================================
# 15–16 — pyproject.toml dependency structure
# ===========================================================================


class TestPyprojectDependencyStructure:
    """pyproject.toml must reflect the correct hardened dependency structure."""

    def _load_pyproject(self) -> dict:
        with _PYPROJECT.open("rb") as fh:
            return tomllib.load(fh)

    def test_rank_bm25_not_in_any_optional_group(self) -> None:
        data = self._load_pyproject()
        optional = data.get("project", {}).get("optional-dependencies", {})
        for group_name, deps in optional.items():
            for dep in deps:
                assert "rank-bm25" not in dep.lower(), (
                    f"rank-bm25 found in optional group '{group_name}'. "
                    "This dependency must be removed."
                )

    def test_ingestion_docx_group_exists(self) -> None:
        data = self._load_pyproject()
        optional = data.get("project", {}).get("optional-dependencies", {})
        assert "docx" in optional, "pyproject.toml must have a 'docx' optional group."
        assert any("python-docx" in dep for dep in optional["docx"])

    def test_ingestion_pdf_group_exists(self) -> None:
        data = self._load_pyproject()
        optional = data.get("project", {}).get("optional-dependencies", {})
        assert "pdf" in optional, "pyproject.toml must have a 'pdf' optional group."
        assert any("PyMuPDF" in dep or "pymupdf" in dep.lower() for dep in optional["pdf"])

    def test_ingestion_ocr_group_exists(self) -> None:
        data = self._load_pyproject()
        optional = data.get("project", {}).get("optional-dependencies", {})
        assert "ocr" in optional, "pyproject.toml must have an 'ocr' optional group."
        ocr_deps = " ".join(optional["ocr"])
        assert "Pillow" in ocr_deps or "pillow" in ocr_deps.lower()
        assert "pytesseract" in ocr_deps.lower()

    def test_retrieval_group_has_faiss_and_sentence_transformers(self) -> None:
        data = self._load_pyproject()
        optional = data.get("project", {}).get("optional-dependencies", {})
        assert "retrieval" in optional
        retrieval_deps = " ".join(optional["retrieval"])
        assert "faiss-cpu" in retrieval_deps
        assert "sentence-transformers" in retrieval_deps

    def test_retrieval_group_does_not_have_rank_bm25(self) -> None:
        data = self._load_pyproject()
        optional = data.get("project", {}).get("optional-dependencies", {})
        retrieval_deps = " ".join(optional.get("retrieval", []))
        assert "rank-bm25" not in retrieval_deps

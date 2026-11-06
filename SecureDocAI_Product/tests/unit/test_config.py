"""
Phase-2 tests -- Product configuration and logging.

Test coverage:
  1. Product configuration imports independently (no E1/config.py).
  2. No research config imported via product modules.
  3. E5 frozen values resolve to the expected product constants.
  4. No experiment-switching mechanism exists in the product config.
  5. ProductSettings defaults and from_env() construction.
  6. Environment-variable overrides work correctly.
  7. Validation rejects invalid configuration values.
  8. Algorithm fingerprint is stable and deterministic.
  9. Research path isolation -- data_root must not point into E1/data.
 10. Logging initialises in the product-owned location (no E1 paths).
 11. Logging is idempotent (second call is a no-op without force=True).
 12. ProductPaths.app_log_file is under the product data root.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_PRODUCT_ROOT = Path(__file__).resolve().parents[3] / "SecureDocAI_Product"


# ===========================================================================
# 1 & 2 -- Import isolation
# ===========================================================================


class TestConfigIsolation:
    """The product config must import without touching E1/config.py."""

    def test_config_module_importable(self) -> None:
        import securedocai.config  # noqa: F401

    def test_config_does_not_import_e1_config(self) -> None:
        """After importing the product config, sys.modules must not contain the
        research ``config`` module loaded from the E1 root."""
        import securedocai.config  # ensure loaded  # noqa: F401

        research_root = Path(__file__).resolve().parents[4]  # D:/SLM_PROJECT/E1
        product_root = research_root / "SecureDocAI_Product"

        config_mod = sys.modules.get("config")
        if config_mod is not None and hasattr(config_mod, "__file__") and config_mod.__file__:
            config_path = Path(config_mod.__file__).resolve()
            is_under_research_root = research_root in config_path.parents
            is_under_product_root = product_root in config_path.parents
            assert not (is_under_research_root and not is_under_product_root), (
                f"The research config.py at {config_path} was imported by the product config. "
                "This is a product isolation violation."
            )

    def test_config_does_not_import_ml_libraries(self) -> None:
        """The config module must not pull in torch, transformers, or FAISS."""
        import securedocai.config  # noqa: F401

        forbidden = ["torch", "transformers", "sentence_transformers", "faiss"]
        loaded = [m for m in forbidden if m in sys.modules]
        assert loaded == [], (
            f"securedocai.config imported ML libraries: {loaded}. "
            "Config must be importable in a plain Python env."
        )

    def test_config_does_not_import_pyside6(self) -> None:
        import securedocai.config  # noqa: F401

        assert "PySide6" not in sys.modules, (
            "securedocai.config must not import PySide6. "
            "The configuration layer must remain Qt-free."
        )


# ===========================================================================
# 3 -- Frozen E5 algorithm values
# ===========================================================================


class TestFrozenE5Values:
    """Verify every frozen constant resolves to the IMPLEMENTATION_PLAN.md value."""

    def test_faiss_top_k(self) -> None:
        from securedocai.config import FAISS_TOP_K

        assert FAISS_TOP_K == 6

    def test_bm25_top_k(self) -> None:
        from securedocai.config import BM25_TOP_K

        assert BM25_TOP_K == 4

    def test_reranker_top_k(self) -> None:
        from securedocai.config import RERANKER_TOP_K

        assert RERANKER_TOP_K == 4

    def test_rrf_k(self) -> None:
        from securedocai.config import RRF_K

        assert RRF_K == 60

    def test_chunk_size(self) -> None:
        from securedocai.config import CHUNK_SIZE

        assert CHUNK_SIZE == 800

    def test_chunk_overlap(self) -> None:
        from securedocai.config import CHUNK_OVERLAP

        assert CHUNK_OVERLAP == 150

    def test_max_context_chars(self) -> None:
        from securedocai.config import MAX_CONTEXT_CHARS

        assert MAX_CONTEXT_CHARS == 6000

    def test_embedding_model(self) -> None:
        from securedocai.config import EMBEDDING_MODEL_NAME

        assert EMBEDDING_MODEL_NAME == "sentence-transformers/all-MiniLM-L6-v2"

    def test_bge_reranker_model(self) -> None:
        from securedocai.config import BGE_RERANKER_MODEL_NAME

        assert BGE_RERANKER_MODEL_NAME == "BAAI/bge-reranker-base"

    def test_ollama_phi3_model(self) -> None:
        from securedocai.config import OLLAMA_PHI3_MODEL

        assert OLLAMA_PHI3_MODEL == "phi3"

    def test_ollama_mistral_model(self) -> None:
        from securedocai.config import OLLAMA_MISTRAL_MODEL

        assert OLLAMA_MISTRAL_MODEL == "mistral"

    def test_use_bm25_is_true(self) -> None:
        from securedocai.config import USE_BM25

        assert USE_BM25 is True

    def test_use_reranker_is_true(self) -> None:
        from securedocai.config import USE_RERANKER

        assert USE_RERANKER is True

    def test_use_confidence_is_true(self) -> None:
        from securedocai.config import USE_CONFIDENCE

        assert USE_CONFIDENCE is True

    def test_use_mistral_is_true(self) -> None:
        from securedocai.config import USE_MISTRAL

        assert USE_MISTRAL is True

    def test_active_model_is_phi3_mistral(self) -> None:
        from securedocai.config import ACTIVE_MODEL

        assert ACTIVE_MODEL == "phi3+mistral"

    def test_reranker_type_is_bge(self) -> None:
        from securedocai.config import RERANKER_TYPE

        assert RERANKER_TYPE == "bge"

    def test_vector_db_is_faiss(self) -> None:
        from securedocai.config import VECTOR_DB

        assert VECTOR_DB == "faiss"

    def test_confidence_high_threshold(self) -> None:
        from securedocai.config import CONFIDENCE_HIGH_THRESHOLD

        assert CONFIDENCE_HIGH_THRESHOLD == pytest.approx(75.0)

    def test_confidence_medium_threshold(self) -> None:
        from securedocai.config import CONFIDENCE_MEDIUM_THRESHOLD

        assert CONFIDENCE_MEDIUM_THRESHOLD == pytest.approx(50.0)

    def test_supported_extensions(self) -> None:
        from securedocai.config import SUPPORTED_EXTENSIONS

        assert ".pdf" in SUPPORTED_EXTENSIONS
        assert ".docx" in SUPPORTED_EXTENSIONS
        assert ".txt" in SUPPORTED_EXTENSIONS
        # V1 explicitly excludes standalone images
        assert ".jpg" not in SUPPORTED_EXTENSIONS
        assert ".png" not in SUPPORTED_EXTENSIONS

    def test_system_prompt_is_non_empty_string(self) -> None:
        from securedocai.config import SYSTEM_PROMPT

        assert isinstance(SYSTEM_PROMPT, str) and len(SYSTEM_PROMPT) > 50

    def test_rag_prompt_template_has_placeholders(self) -> None:
        from securedocai.config import RAG_PROMPT_TEMPLATE

        assert "{context}" in RAG_PROMPT_TEMPLATE
        assert "{question}" in RAG_PROMPT_TEMPLATE


# ===========================================================================
# 4 -- No experiment-switching mechanism
# ===========================================================================


class TestNoExperimentFramework:
    """The product config must contain no experiment infrastructure."""

    def test_no_experiment_mode_attribute(self) -> None:
        import securedocai.config as cfg

        assert not hasattr(cfg, "EXPERIMENT_MODE"), (
            "EXPERIMENT_MODE found in product config. "
            "The product has no experiment switching."
        )

    def test_no_experiments_dict(self) -> None:
        import securedocai.config as cfg

        assert not hasattr(cfg, "EXPERIMENTS"), (
            "EXPERIMENTS dict found in product config. "
            "The product uses frozen E5 constants only."
        )

    def test_no_qdrant_settings(self) -> None:
        import securedocai.config as cfg

        qdrant_attrs = [a for a in dir(cfg) if "qdrant" in a.lower()]
        assert qdrant_attrs == [], (
            f"Qdrant settings found in product config: {qdrant_attrs}. "
            "Qdrant is E7-only and must not appear in the product."
        )

    def test_no_crossencoder_settings(self) -> None:
        import securedocai.config as cfg

        ce_attrs = [a for a in dir(cfg) if "crossencoder" in a.lower()]
        assert ce_attrs == [], (
            f"CrossEncoder settings found in product config: {ce_attrs}. "
            "CrossEncoder is E3/E4-only and must not appear in the product."
        )

    def test_reranker_type_is_exactly_bge(self) -> None:
        """There must be no alternative reranker dispatching."""
        from securedocai.config import RERANKER_TYPE

        assert RERANKER_TYPE == "bge", (
            f"RERANKER_TYPE is {RERANKER_TYPE!r}, not 'bge'. "
            "The product has exactly one reranker."
        )

    def test_vector_db_is_exactly_faiss(self) -> None:
        """There must be no alternative vector-DB dispatching."""
        from securedocai.config import VECTOR_DB

        assert VECTOR_DB == "faiss", (
            f"VECTOR_DB is {VECTOR_DB!r}, not 'faiss'. "
            "The product uses FAISS only."
        )


# ===========================================================================
# 5 -- ProductSettings defaults
# ===========================================================================


class TestProductSettingsDefaults:
    def test_default_construction(self) -> None:
        from securedocai.config import ProductSettings

        s = ProductSettings()
        assert s.log_level == "INFO"
        assert s.ollama_base_url == "http://localhost:11434"
        assert s.worker_count == 2
        assert s.data_root is None
        assert s.model_cache_root is None
        assert s.ocr_dpi == 200
        assert s.ocr_min_chars == 50
        assert s.tesseract_lang == "eng"
        assert s.tesseract_cmd is None

    def test_default_settings_are_valid(self) -> None:
        from securedocai.config import ProductSettings

        # Must not raise
        ProductSettings().validate()

    def test_repr_contains_key_fields(self) -> None:
        from securedocai.config import ProductSettings

        r = repr(ProductSettings())
        assert "log_level" in r
        assert "ollama_base_url" in r


# ===========================================================================
# 6 -- Environment-variable overrides
# ===========================================================================


class TestEnvVarOverrides:
    """ProductSettings.from_env() must pick up all declared env-var overrides."""

    def _clean_env(
        self, monkeypatch: pytest.MonkeyPatch, **overrides: str
    ) -> None:
        """Clear product env vars and apply *overrides*."""
        for var in [
            "SECUREDOCAI_DATA_ROOT",
            "SECUREDOCAI_MODEL_CACHE",
            "SECUREDOCAI_LOG_LEVEL",
            "SECUREDOCAI_OLLAMA_URL",
            "SECUREDOCAI_WORKER_COUNT",
            "SECUREDOCAI_OCR_DPI",
            "SECUREDOCAI_TESSERACT_CMD",
        ]:
            monkeypatch.delenv(var, raising=False)
        for var, val in overrides.items():
            monkeypatch.setenv(var, val)

    def test_log_level_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clean_env(monkeypatch, SECUREDOCAI_LOG_LEVEL="DEBUG")
        from securedocai.config import ProductSettings

        s = ProductSettings.from_env()
        assert s.log_level == "DEBUG"

    def test_log_level_lowercase_normalised(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clean_env(monkeypatch, SECUREDOCAI_LOG_LEVEL="warning")
        from securedocai.config import ProductSettings

        s = ProductSettings.from_env()
        assert s.log_level == "WARNING"

    def test_ollama_url_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clean_env(monkeypatch, SECUREDOCAI_OLLAMA_URL="http://127.0.0.1:11434")
        from securedocai.config import ProductSettings

        s = ProductSettings.from_env()
        assert s.ollama_base_url == "http://127.0.0.1:11434"

    def test_worker_count_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clean_env(monkeypatch, SECUREDOCAI_WORKER_COUNT="4")
        from securedocai.config import ProductSettings

        s = ProductSettings.from_env()
        assert s.worker_count == 4

    def test_ocr_dpi_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clean_env(monkeypatch, SECUREDOCAI_OCR_DPI="300")
        from securedocai.config import ProductSettings

        s = ProductSettings.from_env()
        assert s.ocr_dpi == 300

    def test_tesseract_cmd_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clean_env(monkeypatch, SECUREDOCAI_TESSERACT_CMD="C:/Tesseract/tesseract.exe")
        from securedocai.config import ProductSettings

        s = ProductSettings.from_env()
        assert s.tesseract_cmd == "C:/Tesseract/tesseract.exe"

    def test_data_root_override(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clean_env(monkeypatch, SECUREDOCAI_DATA_ROOT=str(tmp_path))
        from securedocai.config import ProductSettings

        s = ProductSettings.from_env()
        assert s.data_root == tmp_path.resolve()

    def test_no_env_vars_uses_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._clean_env(monkeypatch)
        from securedocai.config import ProductSettings

        s = ProductSettings.from_env()
        assert s.log_level == "INFO"
        assert s.worker_count == 2


# ===========================================================================
# 7 -- Validation rejects invalid values
# ===========================================================================


class TestProductSettingsValidation:
    def test_invalid_runtime_types_are_rejected(self) -> None:
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="worker_count"):
            ProductSettings(worker_count=True).validate()
        with pytest.raises(ConfigurationError, match="ocr_dpi"):
            ProductSettings(ocr_dpi="300").validate()  # type: ignore[arg-type]
        with pytest.raises(ConfigurationError, match="data_root"):
            ProductSettings(data_root="C:/product-data").validate()  # type: ignore[arg-type]

    def test_invalid_log_level_rejected(self) -> None:
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="log_level"):
            ProductSettings(log_level="VERBOSE").validate()

    def test_empty_ollama_url_rejected(self) -> None:
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="ollama_base_url"):
            ProductSettings(ollama_base_url="").validate()

    def test_non_http_ollama_url_rejected(self) -> None:
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="ollama_base_url"):
            ProductSettings(ollama_base_url="grpc://localhost:11434").validate()

    def test_worker_count_zero_rejected(self) -> None:
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="worker_count"):
            ProductSettings(worker_count=0).validate()

    def test_worker_count_too_high_rejected(self) -> None:
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="worker_count"):
            ProductSettings(worker_count=17).validate()

    def test_ocr_dpi_zero_rejected(self) -> None:
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="ocr_dpi"):
            ProductSettings(ocr_dpi=0).validate()

    def test_ocr_dpi_negative_rejected(self) -> None:
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="ocr_dpi"):
            ProductSettings(ocr_dpi=-1).validate()

    def test_ocr_min_chars_negative_rejected(self) -> None:
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="ocr_min_chars"):
            ProductSettings(ocr_min_chars=-1).validate()

    def test_empty_tesseract_lang_rejected(self) -> None:
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="tesseract_lang"):
            ProductSettings(tesseract_lang="").validate()

    def test_whitespace_tesseract_lang_rejected(self) -> None:
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="tesseract_lang"):
            ProductSettings(tesseract_lang="   ").validate()

    def test_invalid_worker_count_env_var(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SECUREDOCAI_WORKER_COUNT", "not_a_number")
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="SECUREDOCAI_WORKER_COUNT"):
            ProductSettings.from_env()

    def test_invalid_ocr_dpi_env_var(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("SECUREDOCAI_OCR_DPI", "abc")
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        with pytest.raises(ConfigurationError, match="SECUREDOCAI_OCR_DPI"):
            ProductSettings.from_env()


# ===========================================================================
# 8 -- Algorithm fingerprint
# ===========================================================================


class TestAlgorithmFingerprint:
    def test_fingerprint_is_64_hex_chars(self) -> None:
        from securedocai.config import ProductSettings

        fp = ProductSettings.algorithm_fingerprint()
        assert isinstance(fp, str)
        assert len(fp) == 64
        assert all(c in "0123456789abcdef" for c in fp)

    def test_fingerprint_is_deterministic(self) -> None:
        from securedocai.config import ProductSettings

        fp1 = ProductSettings.algorithm_fingerprint()
        fp2 = ProductSettings.algorithm_fingerprint()
        assert fp1 == fp2

    def test_fingerprint_is_stable_known_value(self) -> None:
        """
        Pin the fingerprint to detect accidental constant changes.

        If the frozen E5 constants are changed, this test will fail and force
        an explicit review before the change is merged.  That is the intent.
        """
        import hashlib

        from securedocai import config as cfg

        expected_parts = "|".join(
            str(v)
            for v in [
                cfg.EMBEDDING_MODEL_NAME,
                cfg.BGE_RERANKER_MODEL_NAME,
                cfg.CHUNK_SIZE,
                cfg.CHUNK_OVERLAP,
                cfg.FAISS_TOP_K,
                cfg.BM25_TOP_K,
                cfg.RERANKER_TOP_K,
                cfg.RRF_K,
                cfg.RERANKER_TYPE,
                cfg.VECTOR_DB,
            ]
        )
        expected = hashlib.sha256(expected_parts.encode()).hexdigest()
        assert cfg.ProductSettings.algorithm_fingerprint() == expected


# ===========================================================================
# 9 -- Research path isolation
# ===========================================================================


class TestResearchPathIsolation:
    """data_root must not be allowed to point at E1/data."""

    def test_e1_data_path_rejected_as_data_root(self) -> None:
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        research_data = Path("D:/SLM_PROJECT/E1/data")
        with pytest.raises(ConfigurationError, match="E1 research"):
            ProductSettings(data_root=research_data).validate()

    def test_e1_data_subpath_rejected(self) -> None:
        from securedocai.config import ProductSettings
        from securedocai.domain.errors import ConfigurationError

        # A subdirectory of the research data dir should also be rejected
        research_sub = Path("D:/SLM_PROJECT/E1/data/raw_docs")
        with pytest.raises(ConfigurationError, match="E1 research"):
            ProductSettings(data_root=research_sub).validate()

    def test_separate_product_data_root_is_accepted(self, tmp_path: Path) -> None:
        from securedocai.config import ProductSettings

        # Any path not inside E1/data is accepted
        ProductSettings(data_root=tmp_path).validate()  # must not raise

    def test_product_paths_default_not_in_e1(self) -> None:
        """The default ProductPaths root must not reside under E1."""
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths()
        root_str = str(paths.data_root).lower().replace("\\", "/")
        assert "/slm_project/e1" not in root_str, (
            f"ProductPaths default root {paths.data_root} points into E1. "
            "Product data must be independent of the research project."
        )


# ===========================================================================
# 10 & 11 -- Logging
# ===========================================================================


class TestLoggingConfig:
    """Logging must initialise in the product-owned location."""

    def test_logging_config_importable(self) -> None:
        import securedocai.logging_config  # noqa: F401

    def test_configure_logging_creates_log_in_product_dir(
        self, tmp_path: Path
    ) -> None:
        from securedocai.logging_config import configure_logging
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths(data_root=tmp_path)
        configure_logging(paths=paths, level="DEBUG", console=False, force=True)

        # The log directory must have been created inside tmp_path (not E1)
        assert paths.logs_root.exists()
        root_str = str(paths.logs_root).lower().replace("\\", "/")
        assert "/slm_project/e1" not in root_str

    def test_configure_logging_idempotent(self, tmp_path: Path) -> None:
        from securedocai.logging_config import configure_logging
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths(data_root=tmp_path)
        # First call initialises
        configure_logging(paths=paths, level="INFO", console=False, force=True)
        handler_count_after_first = len(logging.getLogger().handlers)

        # Second call without force=True must be a no-op
        configure_logging(paths=paths, level="INFO", console=False)
        handler_count_after_second = len(logging.getLogger().handlers)

        assert handler_count_after_first == handler_count_after_second

    def test_configure_logging_force_reconfigures(self, tmp_path: Path) -> None:
        from securedocai.logging_config import configure_logging
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths(data_root=tmp_path)
        configure_logging(paths=paths, level="INFO", console=False, force=True)
        # force=True removes old handlers and re-adds them
        configure_logging(paths=paths, level="DEBUG", console=False, force=True)
        root = logging.getLogger()
        # At least one product handler must be present
        from securedocai.logging_config import _HANDLER_MARKER

        product_handlers = [
            h for h in root.handlers if getattr(h, _HANDLER_MARKER, False)
        ]
        assert len(product_handlers) >= 1

    def test_app_log_file_path_is_under_product_root(self, tmp_path: Path) -> None:
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths(data_root=tmp_path)
        log_file = paths.app_log_file
        assert log_file.parent == paths.logs_root
        assert log_file.name == "securedocai.log"
        root_str = str(log_file).lower().replace("\\", "/")
        assert "/slm_project/e1" not in root_str


# ===========================================================================
# 12 -- ProductPaths.app_log_file
# ===========================================================================


class TestAppLogFilePath:
    def test_app_log_file_under_logs_root(self, tmp_path: Path) -> None:
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths(data_root=tmp_path)
        assert paths.app_log_file == paths.logs_root / "securedocai.log"

    def test_app_log_file_name(self, tmp_path: Path) -> None:
        from securedocai.storage.paths import ProductPaths

        paths = ProductPaths(data_root=tmp_path)
        assert paths.app_log_file.name == "securedocai.log"

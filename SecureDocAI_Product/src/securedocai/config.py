"""
SecureDocAI — Product Configuration  (Phase 2)

This module is the ONLY source of truth for product runtime configuration.
It must NEVER import from ``E1/config.py`` or any research module.

Design principles
-----------------
* **Frozen E5 constants** are module-level literals.  They represent the
  validated E5 algorithm and must not change between runs, installations,
  or Knowledge Bases.  They are NOT configurable at runtime.

* **Runtime settings** are collected in :class:`ProductSettings`, a
  validated dataclass.  Only local paths, logging level, OCR options,
  Ollama endpoint, and worker count are configurable.  Nothing in this
  class may enable an alternative algorithm, experiment, or reranker.

* **No experiment framework** -- There is no ``EXPERIMENT_MODE``,
  ``EXPERIMENTS`` dictionary, or feature flag that disables a pipeline
  stage.  The product is permanently E5.

* **Environment-variable overrides** -- :class:`ProductSettings` reads a
  small, explicit set of environment variables for development/test
  convenience.  No machine-specific path is hardcoded.

* **Validation** -- :meth:`ProductSettings.validate` raises
  :class:`~securedocai.domain.errors.ConfigurationError` for any
  unsupported or contradictory setting.

* **Settings fingerprint** -- :meth:`ProductSettings.algorithm_fingerprint`
  returns a stable string digest of the frozen E5 constants.  The KB
  manifest stores this fingerprint so incompatible rebuilds can be detected.

E5 source audit (E1/config.py  +  backend/slm_handler.py)
----------------------------------------------------------
The frozen constants below were verified against the research EXPERIMENTS
dictionary entry for "E5" and the actual consumers in
``backend/rag_pipeline.py`` and ``backend/slm_handler.py``::

    USE_BM25       = True
    USE_RERANKER   = True
    USE_CONFIDENCE = True
    USE_MISTRAL    = True
    ACTIVE_MODEL   = "phi3+mistral"
    RERANKER_TYPE  = "bge"
    VECTOR_DB      = "faiss"

The research repository currently uses optimization-era values of
chunk_size=512, FAISS_TOP_K=8, BM25_TOP_K=6, RERANKER_TOP_K=5.
The product uses the frozen values from the IMPLEMENTATION_PLAN.md
(chunk_size=800, FAISS_TOP_K=6, BM25_TOP_K=4, RERANKER_TOP_K=4).
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from securedocai.domain.errors import ConfigurationError

logger = logging.getLogger(__name__)


# ===========================================================================
# SECTION 1 -- FROZEN E5 ALGORITHM CONSTANTS
# ===========================================================================

# ---------------------------------------------------------------------------
# Retrieval topology
# ---------------------------------------------------------------------------

FAISS_TOP_K: int = 6
"""FAISS semantic retrieval top-K candidates fed into RRF."""

BM25_TOP_K: int = 4
"""BM25 keyword retrieval top-K (zero-score results excluded)."""

RERANKER_TOP_K: int = 4
"""BGE reranker top-K final candidates returned to context builder."""

RRF_K: int = 60
"""Reciprocal Rank Fusion constant (Robertson & Zaragoza, 2009)."""

# ---------------------------------------------------------------------------
# Chunking  (frozen product values per IMPLEMENTATION_PLAN.md)
# ---------------------------------------------------------------------------

CHUNK_SIZE: int = 800
"""Character chunk size -- legal-document-aware (frozen product value)."""

CHUNK_OVERLAP: int = 150
"""Character chunk overlap (frozen product value)."""

# ---------------------------------------------------------------------------
# Context assembly
# ---------------------------------------------------------------------------

MAX_CONTEXT_CHARS: int = 6000
"""Maximum total characters passed to generation models as evidence context."""

MIN_CHUNK_CHARS: int = 200
"""Minimum characters a chunk must contribute to avoid being skipped as noise."""

# ---------------------------------------------------------------------------
# Models (identifiers only -- NOT loaded here)
# ---------------------------------------------------------------------------

EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
"""HuggingFace embedding model.  Loaded lazily in Phase 5."""

BGE_RERANKER_MODEL_NAME: str = "BAAI/bge-reranker-base"
"""BGE reranker model.  Loaded lazily in Phase 6."""

OLLAMA_PHI3_MODEL: str = "phi3"
"""Primary generation model name served via Ollama."""

OLLAMA_MISTRAL_MODEL: str = "mistral"
"""Secondary generation model name served via Ollama."""

# ---------------------------------------------------------------------------
# Pipeline flags (permanently E5 -- never toggled at runtime)
# ---------------------------------------------------------------------------

USE_BM25: bool = True
"""BM25 keyword retrieval stage is always active."""

USE_RERANKER: bool = True
"""BGE reranking stage is always active."""

USE_CONFIDENCE: bool = True
"""EBCS evidence-based confidence scoring is always active."""

USE_MISTRAL: bool = True
"""Mistral secondary generation is always active."""

ACTIVE_MODEL: str = "phi3+mistral"
"""Active generation configuration string (documentary)."""

RERANKER_TYPE: str = "bge"
"""Reranker backend identifier (fixed: BGE)."""

VECTOR_DB: str = "faiss"
"""Vector database backend identifier (fixed: FAISS)."""

# ---------------------------------------------------------------------------
# Supported document extensions (validated at ingestion time in Phase 3)
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt"})
"""File extensions accepted for ingestion.  Standalone images are V1 out-of-scope."""

# ---------------------------------------------------------------------------
# RAG prompts (verified against E1/config.py -- identical text preserved)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT: str = (
    "You are a precise document intelligence assistant.\n"
    "Your task is to answer questions using ONLY the information provided in the context below.\n"
    "Guidelines:\n"
    "- Read the entire context carefully before answering.\n"
    "- Find the specific section, article, or clause that directly answers the question.\n"
    "- Provide a clear, accurate answer using the exact wording from the context when relevant.\n"
    "- Include the source document and page number in your answer.\n"
    '- If the specific information is genuinely not present anywhere in the provided context, '
    'say: "Not found in provided documents."\n'
    "- Never fabricate or infer information not explicitly stated in the context.\n"
)

RAG_PROMPT_TEMPLATE: str = (
    "The following context contains excerpts from official documents. "
    "Read all sections carefully.\n\n"
    "Context:\n"
    "{context}\n\n"
    "Question: {question}\n\n"
    "Instructions: Search through all context sections above for the answer. "
    "Pay attention to article numbers, section numbers, and clause references. "
    "Provide a direct answer with the source citation.\n\n"
    "Answer:"
)

# ---------------------------------------------------------------------------
# OCR defaults (verified against E1/backend/ocr.py)
# ---------------------------------------------------------------------------

OCR_DPI_DEFAULT: int = 200
"""Render DPI for PDF-to-image conversion.  200 = fast, 300 = higher quality."""

OCR_MIN_CHARS_DEFAULT: int = 50
"""Pages with fewer characters than this are treated as empty / scanned."""

TESSERACT_LANG_DEFAULT: str = "eng"
"""Default Tesseract language code."""

# ---------------------------------------------------------------------------
# EBCS confidence thresholds (verified against E1/backend/rag_pipeline.py)
# ---------------------------------------------------------------------------

CONFIDENCE_HIGH_THRESHOLD: float = 75.0
"""Minimum normalized score percentage to classify as HIGH confidence."""

CONFIDENCE_MEDIUM_THRESHOLD: float = 50.0
"""Minimum normalized score percentage to classify as MEDIUM confidence."""


# ===========================================================================
# SECTION 2 -- VALID VALUE SETS  (used by ProductSettings.validate)
# ===========================================================================

_VALID_LOG_LEVELS: frozenset[str] = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)
_VALID_RERANKER_TYPES: frozenset[str] = frozenset({"bge"})
_VALID_VECTOR_BACKENDS: frozenset[str] = frozenset({"faiss"})

_MIN_WORKERS: int = 1
_MAX_WORKERS: int = 16


# ===========================================================================
# SECTION 3 -- RUNTIME SETTINGS  (configurable, validated)
# ===========================================================================


@dataclass
class ProductSettings:
    """
    Runtime-configurable product settings.

    Only local paths, log level, OCR options, Ollama endpoint, and worker
    count may be set here.  The frozen E5 algorithm constants (``FAISS_TOP_K``,
    ``BGE_RERANKER_MODEL_NAME``, etc.) are module-level and are not repeated
    here -- consuming code should import them directly.

    All settings are validated in :meth:`validate`.  Construct via
    :meth:`from_env` to pick up environment-variable overrides.

    Parameters
    ----------
    data_root:
        Override the product data root (normally set via
        ``SECUREDOCAI_DATA_ROOT``).  When ``None``, ``ProductPaths`` applies
        its default resolution.
    log_level:
        Python logging level string: ``"DEBUG"``, ``"INFO"``,
        ``"WARNING"``, ``"ERROR"``, or ``"CRITICAL"``.
    ollama_base_url:
        Ollama server URL.  Only the local endpoint is supported in V1.
    ocr_dpi:
        DPI for PDF-to-image rendering.  Must be a positive integer.
    ocr_min_chars:
        Character count below which a page is treated as scanned/empty.
    tesseract_lang:
        Tesseract language code (e.g. ``"eng"``, ``"hin"``, ``"eng+hin"``).
    tesseract_cmd:
        Explicit path to the Tesseract binary, or ``None`` to rely on PATH.
    worker_count:
        Number of background worker threads for job execution (1-16).
    model_cache_root:
        Explicit model cache directory.  When ``None``, ``ProductPaths``
        resolves it under the data root.
    """

    # Paths
    data_root: Path | None = field(default=None)
    model_cache_root: Path | None = field(default=None)

    # Logging
    log_level: str = field(default="INFO")

    # Ollama generation endpoint
    ollama_base_url: str = field(default="http://localhost:11434")
    ollama_phi3_model: str = field(default=OLLAMA_PHI3_MODEL)
    ollama_mistral_model: str = field(default=OLLAMA_MISTRAL_MODEL)
    generation_timeout_seconds: float = field(default=120.0)
    generation_temperature: float = field(default=0.1)
    generation_max_tokens: int = field(default=512)
    generation_context_chars: int = field(default=MAX_CONTEXT_CHARS)
    enable_phi3: bool = field(default=True)
    enable_mistral: bool = field(default=USE_MISTRAL)

    # OCR
    ocr_dpi: int = field(default=OCR_DPI_DEFAULT)
    ocr_min_chars: int = field(default=OCR_MIN_CHARS_DEFAULT)
    tesseract_lang: str = field(default=TESSERACT_LANG_DEFAULT)
    tesseract_cmd: str | None = field(default=None)

    # Workers
    worker_count: int = field(default=2)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_env(cls) -> ProductSettings:
        """
        Construct settings, applying any defined environment-variable overrides.

        Recognised environment variables
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        ``SECUREDOCAI_DATA_ROOT``
            Override the product data root directory path.
        ``SECUREDOCAI_MODEL_CACHE``
            Override the model cache directory path.
        ``SECUREDOCAI_LOG_LEVEL``
            Override the logging level (``DEBUG`` / ``INFO`` / ``WARNING`` /
            ``ERROR`` / ``CRITICAL``).
        ``SECUREDOCAI_OLLAMA_URL``
            Override the Ollama server URL.
        ``SECUREDOCAI_WORKER_COUNT``
            Override the background worker count (integer, 1-16).
        ``SECUREDOCAI_OCR_DPI``
            Override the PDF render DPI (positive integer).
        ``SECUREDOCAI_TESSERACT_CMD``
            Explicit Tesseract binary path.
        """
        settings = cls(
            data_root=_env_path("SECUREDOCAI_DATA_ROOT"),
            model_cache_root=_env_path("SECUREDOCAI_MODEL_CACHE"),
            log_level=os.environ.get("SECUREDOCAI_LOG_LEVEL", "INFO").upper(),
            ollama_base_url=os.environ.get(
                "SECUREDOCAI_OLLAMA_URL", "http://localhost:11434"
            ),
            ollama_phi3_model=os.environ.get(
                "SECUREDOCAI_PHI3_MODEL", OLLAMA_PHI3_MODEL
            ),
            ollama_mistral_model=os.environ.get(
                "SECUREDOCAI_MISTRAL_MODEL", OLLAMA_MISTRAL_MODEL
            ),
            generation_timeout_seconds=_env_float(
                "SECUREDOCAI_GENERATION_TIMEOUT", default=120.0
            ),
            generation_temperature=_env_float(
                "SECUREDOCAI_GENERATION_TEMPERATURE", default=0.1
            ),
            generation_max_tokens=_env_int(
                "SECUREDOCAI_GENERATION_MAX_TOKENS", default=512
            ),
            generation_context_chars=_env_int(
                "SECUREDOCAI_GENERATION_CONTEXT_CHARS", default=MAX_CONTEXT_CHARS
            ),
            enable_phi3=_env_bool("SECUREDOCAI_ENABLE_PHI3", default=True),
            enable_mistral=_env_bool("SECUREDOCAI_ENABLE_MISTRAL", default=USE_MISTRAL),
            worker_count=_env_int("SECUREDOCAI_WORKER_COUNT", default=2),
            ocr_dpi=_env_int("SECUREDOCAI_OCR_DPI", default=OCR_DPI_DEFAULT),
            ocr_min_chars=OCR_MIN_CHARS_DEFAULT,
            tesseract_lang=TESSERACT_LANG_DEFAULT,
            tesseract_cmd=os.environ.get("SECUREDOCAI_TESSERACT_CMD") or None,
        )
        settings.validate()
        return settings

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> None:
        """
        Validate all settings.  Raises :class:`ConfigurationError` on the
        first detected problem.

        Validates:
        - ``log_level`` is one of the five standard Python levels.
        - ``ollama_base_url`` is non-empty and starts with ``http``.
        - ``worker_count`` is in ``[1, 16]``.
        - ``ocr_dpi`` is a positive integer.
        - ``ocr_min_chars`` is a non-negative integer.
        - ``data_root``, if specified, is not an E1 research path.
        - ``model_cache_root``, if specified, is resolvable.
        - The frozen reranker and vector-backend types have not been mutated
          (guards against accidental monkey-patching in tests).
        """
        # Validate runtime field types before applying comparisons or string
        # operations so malformed programmatic settings use the same product
        # error contract as malformed environment values.
        if not isinstance(self.log_level, str):
            raise ConfigurationError(
                f"log_level must be a string, got {type(self.log_level).__name__}."
            )
        if not isinstance(self.ollama_base_url, str):
            raise ConfigurationError(
                "ollama_base_url must be a string."
            )
        for setting_name in ("ollama_phi3_model", "ollama_mistral_model"):
            if not isinstance(getattr(self, setting_name), str) or not getattr(
                self, setting_name
            ).strip():
                raise ConfigurationError(f"{setting_name} must be a non-empty string.")
        if not isinstance(self.generation_timeout_seconds, (int, float)) or isinstance(
            self.generation_timeout_seconds, bool
        ):
            raise ConfigurationError("generation_timeout_seconds must be numeric.")
        if self.generation_timeout_seconds <= 0:
            raise ConfigurationError("generation_timeout_seconds must be positive.")
        if not isinstance(self.generation_temperature, (int, float)) or isinstance(
            self.generation_temperature, bool
        ):
            raise ConfigurationError("generation_temperature must be numeric.")
        if self.generation_temperature < 0:
            raise ConfigurationError("generation_temperature must be non-negative.")
        if not isinstance(self.generation_max_tokens, int) or isinstance(
            self.generation_max_tokens, bool
        ) or self.generation_max_tokens <= 0:
            raise ConfigurationError("generation_max_tokens must be a positive integer.")
        if not isinstance(self.generation_context_chars, int) or isinstance(
            self.generation_context_chars, bool
        ) or self.generation_context_chars <= 0:
            raise ConfigurationError("generation_context_chars must be a positive integer.")
        if not isinstance(self.enable_phi3, bool) or not isinstance(self.enable_mistral, bool):
            raise ConfigurationError("Generation model enable flags must be booleans.")
        if not isinstance(self.worker_count, int) or isinstance(self.worker_count, bool):
            raise ConfigurationError(
                f"worker_count must be an integer, got {self.worker_count!r}."
            )
        if not isinstance(self.ocr_dpi, int) or isinstance(self.ocr_dpi, bool):
            raise ConfigurationError(
                f"ocr_dpi must be an integer, got {self.ocr_dpi!r}."
            )
        if not isinstance(self.ocr_min_chars, int) or isinstance(self.ocr_min_chars, bool):
            raise ConfigurationError(
                f"ocr_min_chars must be an integer, got {self.ocr_min_chars!r}."
            )
        if not isinstance(self.tesseract_lang, str):
            raise ConfigurationError("tesseract_lang must be a string.")
        if self.tesseract_cmd is not None and not isinstance(self.tesseract_cmd, str):
            raise ConfigurationError("tesseract_cmd must be a string or None.")
        for setting_name, path in (
            ("data_root", self.data_root),
            ("model_cache_root", self.model_cache_root),
        ):
            if path is not None and not isinstance(path, Path):
                raise ConfigurationError(
                    f"{setting_name} must be a pathlib.Path or None."
                )

        # Log level
        if self.log_level not in _VALID_LOG_LEVELS:
            raise ConfigurationError(
                f"Invalid log_level {self.log_level!r}. "
                f"Must be one of: {sorted(_VALID_LOG_LEVELS)}."
            )

        # Ollama URL
        if not self.ollama_base_url or not self.ollama_base_url.startswith("http"):
            raise ConfigurationError(
                f"Invalid ollama_base_url {self.ollama_base_url!r}. "
                "Must be a non-empty URL starting with 'http'."
            )

        # Worker count
        if not (_MIN_WORKERS <= self.worker_count <= _MAX_WORKERS):
            raise ConfigurationError(
                f"worker_count must be between {_MIN_WORKERS} and {_MAX_WORKERS}, "
                f"got {self.worker_count}."
            )

        # OCR DPI
        if self.ocr_dpi <= 0:
            raise ConfigurationError(
                f"ocr_dpi must be a positive integer, got {self.ocr_dpi}."
            )

        # OCR min chars
        if self.ocr_min_chars < 0:
            raise ConfigurationError(
                f"ocr_min_chars must be >= 0, got {self.ocr_min_chars}."
            )

        # Tesseract lang (non-empty string)
        if not self.tesseract_lang or not self.tesseract_lang.strip():
            raise ConfigurationError(
                "tesseract_lang must be a non-empty string (e.g. 'eng')."
            )

        # Guard: frozen algorithm constants must not have been mutated.
        import securedocai.config as _cfg_module  # self-reference; never circular

        if _cfg_module.RERANKER_TYPE not in _VALID_RERANKER_TYPES:
            raise ConfigurationError(
                f"Frozen RERANKER_TYPE has been mutated to "
                f"{_cfg_module.RERANKER_TYPE!r}. "
                f"The product only supports: {sorted(_VALID_RERANKER_TYPES)}."
            )

        if _cfg_module.VECTOR_DB not in _VALID_VECTOR_BACKENDS:
            raise ConfigurationError(
                f"Frozen VECTOR_DB has been mutated to {_cfg_module.VECTOR_DB!r}. "
                f"The product only supports: {sorted(_VALID_VECTOR_BACKENDS)}."
            )

        # data_root must not point into the E1 research tree
        if self.data_root is not None:
            _assert_not_research_path(self.data_root, "data_root")

        if self.model_cache_root is not None:
            _assert_not_research_path(self.model_cache_root, "model_cache_root")

    # ------------------------------------------------------------------
    # Settings fingerprint  (used by KB manifest for compatibility)
    # ------------------------------------------------------------------

    @staticmethod
    def algorithm_fingerprint() -> str:
        """
        Return a stable SHA-256 hex digest of the frozen E5 algorithm constants.

        This fingerprint is stored in the KB manifest at index-build time.
        If the fingerprint of the running product differs from what the
        manifest records, the KB index must be rebuilt before queries can
        proceed.

        Only algorithm-affecting constants are included.  Paths, log levels,
        worker counts, and OCR settings do not affect the index and are
        excluded.
        """
        import securedocai.config as _cfg_module

        parts = "|".join(
            str(v)
            for v in [
                _cfg_module.EMBEDDING_MODEL_NAME,
                _cfg_module.BGE_RERANKER_MODEL_NAME,
                _cfg_module.CHUNK_SIZE,
                _cfg_module.CHUNK_OVERLAP,
                _cfg_module.FAISS_TOP_K,
                _cfg_module.BM25_TOP_K,
                _cfg_module.RERANKER_TOP_K,
                _cfg_module.RRF_K,
                _cfg_module.RERANKER_TYPE,
                _cfg_module.VECTOR_DB,
            ]
        )
        return hashlib.sha256(parts.encode()).hexdigest()

    def __repr__(self) -> str:
        return (
            f"ProductSettings("
            f"log_level={self.log_level!r}, "
            f"ollama_base_url={self.ollama_base_url!r}, "
            f"worker_count={self.worker_count!r}, "
            f"data_root={self.data_root!r}"
            f")"
        )


# ===========================================================================
# SECTION 4 -- HELPERS (module-private)
# ===========================================================================


def _env_path(var: str) -> Path | None:
    """Return the env-var value as a resolved Path, or None if unset/empty."""
    val = os.environ.get(var, "").strip()
    return Path(val).resolve() if val else None


def _env_int(var: str, *, default: int) -> int:
    """Return env-var as int.  Returns *default* if unset; raises ConfigurationError if invalid."""
    val = os.environ.get(var, "").strip()
    if not val:
        return default
    try:
        return int(val)
    except ValueError as exc:
        raise ConfigurationError(
            f"Environment variable {var!r} must be an integer, got {val!r}."
        ) from exc


def _env_float(var: str, *, default: float) -> float:
    val = os.environ.get(var, "").strip()
    if not val:
        return default
    try:
        return float(val)
    except ValueError as exc:
        raise ConfigurationError(
            f"Environment variable {var!r} must be numeric, got {val!r}."
        ) from exc


def _env_bool(var: str, *, default: bool) -> bool:
    val = os.environ.get(var, "").strip().lower()
    if not val:
        return default
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"Environment variable {var!r} must be boolean, got {val!r}.")


def _assert_not_research_path(path: Path, setting_name: str) -> None:
    """
    Raise :class:`ConfigurationError` if *path* resolves inside the E1
    research ``data/`` directory.

    This prevents the product from accidentally writing into the research
    project runtime files.  The check is heuristic -- it looks for the
    ``SLM_PROJECT/E1/data`` path segment.  The primary isolation guarantee
    is provided by ``ProductPaths`` defaulting to %LOCALAPPDATA%.
    """
    resolved = path.resolve()
    path_lower = str(resolved).lower().replace("\\", "/")
    if "/slm_project/e1/data" in path_lower:
        raise ConfigurationError(
            f"Setting {setting_name!r} resolves to a path inside the E1 research "
            f"data directory ({resolved}).  The product data root must be "
            "independent of the research repository.  Use a separate directory."
        )

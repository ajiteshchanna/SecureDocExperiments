"""
SecureDocAI — Storage path abstraction (Phase 2).

Provides a product-owned, Windows-friendly path layout for all runtime data.
This module is the single source of truth for where the product stores:

- Knowledge Bases and their sub-directories
- ML model caches  (product-owned, never the developer's global HF cache)
- Application logs
- Temporary processing files

ISOLATION GUARANTEE
-------------------
No path in this module points to or depends on the research repository's
``data/`` directory or any path relative to ``E1/``.  The product data root
defaults to ``%LOCALAPPDATA%\\SecureDocAI`` and can be overridden via the
``SECUREDOCAI_DATA_ROOT`` environment variable (for development / testing).

MODEL CACHE OWNERSHIP
----------------------
Each ML model required by the E5 pipeline has a dedicated sub-directory
under ``model_cache_root`` (default: ``<data_root>/model_cache``).
Model names containing ``/`` (e.g. ``sentence-transformers/all-MiniLM-L6-v2``)
are flattened to ``sentence-transformers--all-MiniLM-L6-v2`` to avoid nested
directories and to match the HuggingFace ``--`` snapshot-download convention.

The product never reads from ``~/.cache/huggingface`` at runtime.  Model
loading code must pass the product-resolved path explicitly and must use
``local_files_only=True`` so that no network access is attempted.

The final installation paths for Windows packaging (e.g., ``%PROGRAMDATA%``)
will be finalised in the packaging phase and wired here without changing
the rest of the product code.
"""

from __future__ import annotations

import os
from pathlib import Path, PureWindowsPath

from securedocai.domain.errors import PathError

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Environment variable that overrides the product data root (for dev/tests).
ENV_DATA_ROOT = "SECUREDOCAI_DATA_ROOT"

#: Default data root: %LOCALAPPDATA%\SecureDocAI  (Windows per-user app data)
_DEFAULT_DATA_ROOT_WIN = Path(os.environ.get("LOCALAPPDATA", "C:/Users/Public")) / "SecureDocAI"

#: Sub-directory names within the data root.
_DIR_KNOWLEDGE_BASES = "knowledge_bases"
_DIR_MODEL_CACHE = "model_cache"
_DIR_LOGS = "logs"
_DIR_TEMP = "temp"


# ---------------------------------------------------------------------------
# ProductPaths
# ---------------------------------------------------------------------------


class ProductPaths:
    """
    Resolves and (optionally) creates all product-owned runtime directories.

    All callers should obtain paths through this class rather than constructing
    ``Path`` objects directly from strings scattered across the codebase.

    Example::

        paths = ProductPaths()          # uses default or env-var root
        kb_dir = paths.kb_root(kb_id)  # .../knowledge_bases/<kb_id>/
        paths.ensure_all()              # create missing directories

    Parameters
    ----------
    data_root:
        Override the data root for testing.  If *None*, the value of
        ``SECUREDOCAI_DATA_ROOT`` is checked first; if unset, the Windows
        per-user default is used.
    """

    def __init__(self, data_root: Path | None = None) -> None:
        if data_root is not None:
            self._root = Path(data_root).resolve()
        else:
            env_val = os.environ.get(ENV_DATA_ROOT)
            self._root = Path(env_val).resolve() if env_val else _DEFAULT_DATA_ROOT_WIN

    # ------------------------------------------------------------------
    # Root accessors
    # ------------------------------------------------------------------

    @property
    def data_root(self) -> Path:
        """Top-level product data directory."""
        return self._root

    @property
    def knowledge_bases_root(self) -> Path:
        """Directory that contains all Knowledge Base sub-directories."""
        return self._root / _DIR_KNOWLEDGE_BASES

    @property
    def model_cache_root(self) -> Path:
        """Directory where ML model files are cached offline."""
        return self._root / _DIR_MODEL_CACHE

    @property
    def logs_root(self) -> Path:
        """Directory for rotating application log files."""
        return self._root / _DIR_LOGS

    @property
    def app_log_file(self) -> Path:
        """Path to the main rotating application log file ``securedocai.log``."""
        return self.logs_root / "securedocai.log"

    @property
    def temp_root(self) -> Path:
        """Scratch space for in-progress processing artifacts."""
        return self._root / _DIR_TEMP

    # ------------------------------------------------------------------
    # Per-KB paths
    # ------------------------------------------------------------------

    def kb_root(self, kb_id: str) -> Path:
        """Root directory for a single Knowledge Base."""
        _validate_identifier(kb_id, "kb_id")
        return self.knowledge_bases_root / kb_id

    def kb_metadata_file(self, kb_id: str) -> Path:
        """Path to ``kb.json`` — KB identity and settings fingerprint."""
        return self.kb_root(kb_id) / "kb.json"

    def kb_state_file(self, kb_id: str) -> Path:
        """Path to ``state.json`` — processing/index readiness and last error."""
        return self.kb_root(kb_id) / "state.json"

    def kb_documents_dir(self, kb_id: str) -> Path:
        """Directory holding original uploaded document files."""
        return self.kb_root(kb_id) / "documents"

    def kb_document_dir(self, kb_id: str, document_id: str) -> Path:
        """Per-document directory (holds ``original.<ext>``)."""
        _validate_identifier(document_id, "document_id")
        return self.kb_documents_dir(kb_id) / document_id

    def kb_extracted_dir(self, kb_id: str) -> Path:
        """Directory holding per-document extracted text JSON files."""
        return self.kb_root(kb_id) / "extracted"

    def kb_extracted_file(self, kb_id: str, document_id: str) -> Path:
        """Path to ``<document_id>.json`` extracted text record."""
        return self.kb_extracted_dir(kb_id) / f"{document_id}.json"

    def kb_chunks_dir(self, kb_id: str) -> Path:
        """Directory holding the KB chunk corpus."""
        return self.kb_root(kb_id) / "chunks"

    def kb_chunks_file(self, kb_id: str) -> Path:
        """Path to ``chunks.jsonl`` — the stable chunk corpus for this KB."""
        return self.kb_chunks_dir(kb_id) / "chunks.jsonl"

    def kb_indexes_dir(self, kb_id: str) -> Path:
        """Directory holding FAISS and BM25 index files."""
        return self.kb_root(kb_id) / "indexes"

    def kb_faiss_dir(self, kb_id: str) -> Path:
        """Directory holding the FAISS index files."""
        return self.kb_indexes_dir(kb_id) / "faiss"

    def kb_faiss_index_file(self, kb_id: str) -> Path:
        """Path to ``index.faiss``."""
        return self.kb_faiss_dir(kb_id) / "index.faiss"

    def kb_faiss_pkl_file(self, kb_id: str) -> Path:
        """Path to ``index.pkl`` (docstore / metadata)."""
        return self.kb_faiss_dir(kb_id) / "index.pkl"

    def kb_bm25_dir(self, kb_id: str) -> Path:
        """Directory holding the BM25 index files."""
        return self.kb_indexes_dir(kb_id) / "bm25"

    def kb_bm25_index_file(self, kb_id: str) -> Path:
        """Path to ``index.json`` — serialised BM25 index."""
        return self.kb_bm25_dir(kb_id) / "index.json"

    def kb_index_manifest_file(self, kb_id: str) -> Path:
        """Path to ``manifest.json`` — model fingerprints and corpus version."""
        return self.kb_indexes_dir(kb_id) / "manifest.json"

    def kb_logs_dir(self, kb_id: str) -> Path:
        """Per-KB log directory."""
        return self.kb_root(kb_id) / "logs"

    # ------------------------------------------------------------------
    # Per-model cache paths
    # ------------------------------------------------------------------

    def model_dir(self, model_name: str) -> Path:
        """
        Return the product-owned cache directory for *model_name*.

        The HuggingFace ``/`` separator is replaced with ``--`` to avoid
        nested directories and to match the HuggingFace snapshot convention
        (e.g. ``sentence-transformers/all-MiniLM-L6-v2`` →
        ``sentence-transformers--all-MiniLM-L6-v2``).

        Model-loading code should pass this path (not the raw model name)
        when calling ``SentenceTransformer(..., cache_folder=...)`` or
        ``CrossEncoder(..., cache_folder=...)`` so that models are stored
        in a product-owned location, not the developer's global HF cache.

        The directory is **not** created automatically; callers that need
        to verify a model is present should check ``path.exists()`` and
        raise :class:`~securedocai.domain.errors.ModelNotAvailableError`
        before attempting to load.
        """
        safe_name = model_name.replace("/", "--")
        return self.model_cache_root / safe_name

    @property
    def embedding_model_dir(self) -> Path:
        """Product-owned cache directory for the E5 embedding model."""
        from securedocai.config import EMBEDDING_MODEL_NAME  # avoid import cycle

        return self.model_dir(EMBEDDING_MODEL_NAME)

    @property
    def reranker_model_dir(self) -> Path:
        """Product-owned cache directory for the E5 BGE reranker model."""
        from securedocai.config import BGE_RERANKER_MODEL_NAME  # avoid import cycle

        return self.model_dir(BGE_RERANKER_MODEL_NAME)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def ensure_all(self) -> None:
        """
        Create the top-level product directories if they do not exist.

        Raises :class:`~securedocai.domain.errors.PathError` if a directory
        cannot be created (e.g., due to permissions).
        """
        for directory in (
            self._root,
            self.knowledge_bases_root,
            self.model_cache_root,
            self.logs_root,
            self.temp_root,
        ):
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise PathError(
                    path=str(directory),
                    detail=f"Cannot create product directory: {exc}",
                ) from exc

    def ensure_kb(self, kb_id: str) -> None:
        """
        Create directories required for Knowledge Base and document setup.

        Index directories and per-KB logs are created by their respective
        future lifecycle components when those artifacts are built.

        Raises :class:`~securedocai.domain.errors.PathError` on failure.
        """
        for directory in (
            self.kb_root(kb_id),
            self.kb_documents_dir(kb_id),
            self.kb_extracted_dir(kb_id),
            self.kb_chunks_dir(kb_id),
        ):
            try:
                directory.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise PathError(
                    path=str(directory),
                    detail=f"Cannot create KB directory: {exc}",
                ) from exc

    def __repr__(self) -> str:  # pragma: no cover
        return f"ProductPaths(data_root={self._root!r})"


def _validate_identifier(identifier: str, name: str) -> None:
    """Reject identifiers that could be interpreted as filesystem paths."""
    if (
        not isinstance(identifier, str)
        or not identifier.strip()
        or identifier in {".", ".."}
        or "/" in identifier
        or "\\" in identifier
        or Path(identifier).is_absolute()
        or PureWindowsPath(identifier).is_absolute()
    ):
        raise PathError(
            path=identifier if isinstance(identifier, str) else repr(identifier),
            detail=f"{name} must be a single non-empty filesystem-safe identifier",
        )

"""Lazy local embedding service for the fixed E5 model.

Model cache contract
--------------------
The product owns the model cache directory.  The caller may supply an explicit
``model_path`` to pin the model to a product-owned directory (e.g.
``ProductPaths.embedding_model_dir``).

When ``model_path`` is supplied:

* ``SentenceTransformer`` is called with that path as the first positional
  argument so it loads from that exact directory.
* ``local_files_only=True`` is always set to prevent any network access.

When ``model_path`` is ``None`` (development default):

* The HuggingFace model name (``EMBEDDING_MODEL_NAME``) is used, and
  ``local_files_only=True`` is still set so that loading succeeds only if the
  model is already cached somewhere (e.g. the developer's ``~/.cache/hugging
  face``).  This keeps the development workflow unchanged while ensuring no
  automatic download happens.

In the packaged installer the orchestration layer will always supply an
explicit ``model_path`` under the bundle's data directory.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from securedocai.config import EMBEDDING_MODEL_NAME
from securedocai.domain.errors import ModelError, ModelNotAvailableError


class EmbeddingService:
    """Loads SentenceTransformer only when embeddings are requested.

    Parameters
    ----------
    model:
        Pre-loaded SentenceTransformer instance (useful in tests).
    device:
        Torch device string (e.g. ``\"cpu\"``).
    model_path:
        Optional product-owned directory from which to load the model.
        When supplied it **must** contain the full model snapshot (as
        downloaded by a prior ``snapshot_download`` or manual copy).
        When ``None`` the HuggingFace model-name identifier is used with
        ``local_files_only=True``.
    """

    def __init__(
        self,
        model: Any | None = None,
        device: str = "cpu",
        model_path: Path | None = None,
    ) -> None:
        self._model = model
        self._device = device
        self._model_path = model_path

    @property
    def model_name(self) -> str:
        return EMBEDDING_MODEL_NAME

    @property
    def dimension(self) -> int:
        if self._model is None:
            raise ModelError(self.model_name, "Embedding model has not been loaded.")
        get_dimension = getattr(
            self._model,
            "get_embedding_dimension",
            self._model.get_sentence_embedding_dimension,
        )
        dimension = get_dimension()
        if not isinstance(dimension, int) or dimension <= 0:
            raise ModelError(self.model_name, "Embedding model returned an invalid dimension.")
        return dimension

    def load(self) -> Any:
        if self._model is not None:
            return self._model
        if self._model_path is not None and not self._model_path.is_dir():
            raise ModelNotAvailableError(
                self.model_name,
                detail=f"Product-owned model directory is missing: {self._model_path}",
            )
        try:
            from sentence_transformers import SentenceTransformer

            # Use the explicit product path when available; fall back to the
            # HuggingFace model-name identifier for development environments.
            # local_files_only=True prevents any network access in both cases.
            location: str = (
                str(self._model_path) if self._model_path is not None else EMBEDDING_MODEL_NAME
            )
            self._model = SentenceTransformer(
                location,
                device=self._device,
                local_files_only=True,
            )
            return self._model
        except Exception as exc:
            raise ModelNotAvailableError(self.model_name) from exc

    def encode(self, texts: Sequence[str]) -> Any:
        try:
            return self.load().encode(
                list(texts),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(self.model_name, "Embedding generation failed.", cause=exc) from exc

    def encode_query(self, query: str) -> Any:
        return self.encode([query])[0]

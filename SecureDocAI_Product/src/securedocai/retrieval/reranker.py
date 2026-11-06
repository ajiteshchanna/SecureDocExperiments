"""Lazy BGE reranking for E5 candidate chunks.

Model cache contract
--------------------
Same model-cache ownership contract as ``EmbeddingService``.  The caller may
supply an explicit ``model_path`` (a product-owned directory) to ensure the
reranker is loaded from the bundle rather than from the developer's global
HuggingFace cache.

``local_files_only=True`` is always set so that no network access is attempted
in any environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from securedocai.config import BGE_RERANKER_MODEL_NAME, RERANKER_TOP_K
from securedocai.domain.errors import ModelError, ModelNotAvailableError
from securedocai.domain.models import Chunk


@dataclass(frozen=True)
class RerankedChunk:
    chunk: Chunk
    score: float


class BGEReranker:
    """Loads the BGE CrossEncoder only when reranking is requested.

    Parameters
    ----------
    model:
        Pre-loaded CrossEncoder instance (useful in tests).
    device:
        Torch device string (e.g. ``\"cpu\"``).
    model_path:
        Optional product-owned directory from which to load the CrossEncoder.
        When supplied it **must** contain the full model snapshot.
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

    def load(self) -> Any:
        if self._model is not None:
            return self._model
        if self._model_path is not None and not self._model_path.is_dir():
            raise ModelNotAvailableError(
                BGE_RERANKER_MODEL_NAME,
                detail=f"Product-owned model directory is missing: {self._model_path}",
            )
        try:
            from sentence_transformers import CrossEncoder

            # Use the explicit product path when available; fall back to the
            # HuggingFace model-name identifier for development environments.
            # local_files_only=True prevents any network access in both cases.
            location: str = (
                str(self._model_path) if self._model_path is not None else BGE_RERANKER_MODEL_NAME
            )
            self._model = CrossEncoder(
                location,
                device=self._device,
                local_files_only=True,
            )
            return self._model
        except Exception as exc:
            raise ModelNotAvailableError(BGE_RERANKER_MODEL_NAME) from exc

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Chunk, float]],
        top_k: int = RERANKER_TOP_K,
    ) -> list[RerankedChunk]:
        if not candidates:
            return []
        try:
            scores = [float(score) for score in self.load().predict(
                [(query, chunk.text) for chunk, _ in candidates]
            )]
            minimum, maximum = min(scores), max(scores)
            span = maximum - minimum
            normalized = (
                [(score - minimum) / span for score in scores]
                if span > 1e-9
                else [1.0] * len(scores)
            )
            ranked = sorted(
                zip((chunk for chunk, _ in candidates), normalized, strict=True),
                key=lambda item: (-item[1], item[0].chunk_id),
            )
            return [RerankedChunk(chunk, float(score)) for chunk, score in ranked[:top_k]]
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(BGE_RERANKER_MODEL_NAME, "BGE reranking failed.", cause=exc) from exc

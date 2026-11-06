"""Atomic, typed compatibility metadata for per-KB retrieval indexes."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from securedocai.config import (
    BGE_RERANKER_MODEL_NAME,
    EMBEDDING_MODEL_NAME,
    RERANKER_TYPE,
    USE_BM25,
    VECTOR_DB,
)
from securedocai.domain.errors import IndexCorruptedError
from securedocai.storage.paths import ProductPaths

INDEX_SCHEMA_VERSION = "1"


@dataclass(frozen=True)
class IndexManifest:
    kb_id: str
    corpus_fingerprint: str
    chunk_count: int
    embedding_model: str
    embedding_dimension: int
    vector_backend: str
    bm25_enabled: bool
    reranker_type: str
    reranker_model: str
    algorithm_fingerprint: str
    created_at: str
    schema_version: str = INDEX_SCHEMA_VERSION

    @classmethod
    def create(
        cls,
        kb_id: str,
        corpus_fingerprint: str,
        chunk_count: int,
        embedding_dimension: int,
        algorithm_fingerprint: str,
    ) -> IndexManifest:
        return cls(
            kb_id=kb_id,
            corpus_fingerprint=corpus_fingerprint,
            chunk_count=chunk_count,
            embedding_model=EMBEDDING_MODEL_NAME,
            embedding_dimension=embedding_dimension,
            vector_backend=VECTOR_DB,
            bm25_enabled=USE_BM25,
            reranker_type=RERANKER_TYPE,
            reranker_model=BGE_RERANKER_MODEL_NAME,
            algorithm_fingerprint=algorithm_fingerprint,
            created_at=datetime.now(UTC).isoformat(),
        )


def save_manifest(paths: ProductPaths, manifest: IndexManifest) -> None:
    _atomic_json(paths.kb_index_manifest_file(manifest.kb_id), asdict(manifest))


def load_manifest(paths: ProductPaths, kb_id: str) -> IndexManifest:
    path = paths.kb_index_manifest_file(kb_id)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return IndexManifest(**payload)
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise IndexCorruptedError(kb_id, "index manifest is missing or invalid") from exc


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

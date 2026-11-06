"""Per-KB FAISS persistence and similarity search."""

from __future__ import annotations

import os
import pickle
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from securedocai.config import FAISS_TOP_K
from securedocai.domain.errors import IndexCorruptedError, IndexNotFoundError, ModelError
from securedocai.domain.models import Chunk, ExtractionMethod
from securedocai.retrieval.embeddings import EmbeddingService
from securedocai.storage.paths import ProductPaths


@dataclass(frozen=True)
class FAISSHit:
    chunk: Chunk
    score: float


class FAISSStore:
    """Builds and loads one FAISS index per Knowledge Base."""

    def __init__(self, paths: ProductPaths, embeddings: EmbeddingService) -> None:
        self.paths = paths
        self.embeddings = embeddings
        self._index: Any | None = None
        self._chunks: list[Chunk] = []
        self._kb_id: str | None = None

    def build(self, kb_id: str, chunks: list[Chunk]) -> int:
        if not chunks:
            raise IndexCorruptedError(kb_id, "cannot build a FAISS index from an empty corpus")
        try:
            import faiss
            import numpy as np
        except ImportError as exc:
            raise ModelError("faiss-cpu", "FAISS is not installed.", cause=exc) from exc
        vectors = np.asarray(
            self.embeddings.encode([chunk.text for chunk in chunks]),
            dtype="float32",
        )
        dimension = int(vectors.shape[1])
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)
        target_dir = self.paths.kb_faiss_dir(kb_id)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        temporary_dir = Path(tempfile.mkdtemp(prefix=".faiss-", dir=target_dir.parent))
        try:
            faiss.write_index(index, str(temporary_dir / "index.faiss"))
            _atomic_pickle(temporary_dir / "index.pkl", [_chunk_payload(chunk) for chunk in chunks])
            _replace_directory(temporary_dir, target_dir)
        finally:
            if temporary_dir.exists():
                _remove_directory(temporary_dir)
        self._index, self._chunks, self._kb_id = index, chunks, kb_id
        return dimension

    def load(self, kb_id: str) -> None:
        index_path = self.paths.kb_faiss_index_file(kb_id)
        metadata_path = self.paths.kb_faiss_pkl_file(kb_id)
        if not index_path.is_file() or not metadata_path.is_file():
            raise IndexNotFoundError(kb_id, "FAISS files are missing")
        try:
            import faiss

            self._index = faiss.read_index(str(index_path))
            with metadata_path.open("rb") as handle:
                payload = pickle.load(handle)
            self._chunks = [_chunk_from_payload(item, kb_id) for item in payload]
            self._kb_id = kb_id
        except Exception as exc:
            raise IndexCorruptedError(kb_id, "FAISS files could not be loaded") from exc

    def search(self, kb_id: str, query: str, top_k: int = FAISS_TOP_K) -> list[FAISSHit]:
        if self._kb_id != kb_id or self._index is None:
            self.load(kb_id)
        try:
            import numpy as np

            index = self._index
            if index is None:
                raise IndexNotFoundError(kb_id, "FAISS index is not loaded")
            vector = np.asarray([self.embeddings.encode_query(query)], dtype="float32")
            scores, indices = index.search(vector, min(top_k, len(self._chunks)))
            return [
                FAISSHit(self._chunks[int(index)], float(score))
                for score, index in zip(scores[0], indices[0], strict=True)
                if int(index) >= 0
            ]
        except Exception as exc:
            raise IndexCorruptedError(kb_id, "FAISS query failed") from exc


def _chunk_payload(chunk: Chunk) -> dict[str, Any]:
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "kb_id": chunk.kb_id,
        "text": chunk.text,
        "source": chunk.source,
        "page": chunk.page,
        "extraction_method": chunk.extraction_method.value,
        "start_index": chunk.start_index,
    }


def _chunk_from_payload(payload: dict[str, Any], kb_id: str) -> Chunk:
    if payload["kb_id"] != kb_id:
        raise ValueError("FAISS metadata belongs to another Knowledge Base")
    return Chunk(
        chunk_id=str(payload["chunk_id"]),
        document_id=str(payload["document_id"]),
        kb_id=kb_id,
        text=str(payload["text"]),
        source=str(payload["source"]),
        page=payload.get("page"),
        extraction_method=ExtractionMethod(payload["extraction_method"]),
        start_index=int(payload["start_index"]),
    )


def _atomic_pickle(path: Path, value: object) -> None:
    with path.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        handle.flush()
        os.fsync(handle.fileno())


def _replace_directory(source: Path, target: Path) -> None:
    backup = target.with_name(f".{target.name}.old")
    if backup.exists():
        _remove_directory(backup)
    moved_old = False
    try:
        if target.exists():
            os.replace(target, backup)
            moved_old = True
        os.replace(source, target)
    except OSError:
        if moved_old and not target.exists() and backup.exists():
            os.replace(backup, target)
        raise
    if backup.exists():
        _remove_directory(backup)


def _remove_directory(path: Path) -> None:
    import shutil

    shutil.rmtree(path)

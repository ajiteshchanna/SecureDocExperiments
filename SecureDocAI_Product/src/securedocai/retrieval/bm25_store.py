"""Per-KB deterministic BM25 indexing and persistence."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from securedocai.config import BM25_TOP_K
from securedocai.domain.errors import IndexCorruptedError, IndexNotFoundError
from securedocai.domain.models import Chunk
from securedocai.storage.paths import ProductPaths


def tokenize_for_bm25(text: str) -> list[str]:
    """Match E1 legal-aware token behavior without importing E1."""
    cleaned = text.lower()
    tokens: list[str] = []
    for raw in cleaned.split():
        word = raw.strip("\"'()[]{}.,;:!?")
        if not word:
            continue
        if "-" in word:
            parts = [part for part in word.split("-") if part]
            tokens.extend([word, *parts])
        else:
            tokens.append(word)
    return tokens


@dataclass(frozen=True)
class BM25Hit:
    chunk: Chunk
    score: float


class BM25Store:
    """A reloadable BM25 representation scoped to one KB and corpus hash."""

    def __init__(self, paths: ProductPaths) -> None:
        self.paths = paths
        self._tokens: list[list[str]] | None = None
        self._chunks: list[Chunk] = []
        self._kb_id: str | None = None

    def build(self, kb_id: str, chunks: list[Chunk], fingerprint: str) -> None:
        tokens = [tokenize_for_bm25(chunk.text) for chunk in chunks]
        payload = {
            "kb_id": kb_id,
            "corpus_fingerprint": fingerprint,
            "chunk_ids": [chunk.chunk_id for chunk in chunks],
            "tokens": tokens,
        }
        _atomic_json(self.paths.kb_bm25_index_file(kb_id), payload)
        self._kb_id, self._tokens, self._chunks = kb_id, tokens, chunks

    def load(self, kb_id: str, chunks: list[Chunk], fingerprint: str) -> None:
        path = self.paths.kb_bm25_index_file(kb_id)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload["kb_id"] != kb_id or payload["corpus_fingerprint"] != fingerprint:
                raise IndexCorruptedError(kb_id, "BM25 corpus fingerprint mismatch")
            if payload["chunk_ids"] != [chunk.chunk_id for chunk in chunks]:
                raise IndexCorruptedError(kb_id, "BM25 chunk ordering mismatch")
            self._kb_id = kb_id
            self._tokens = [[str(token) for token in row] for row in payload["tokens"]]
            self._chunks = chunks
        except IndexCorruptedError:
            raise
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise IndexNotFoundError(kb_id, "BM25 index is missing or corrupted") from exc

    def search(self, query: str, top_k: int = BM25_TOP_K) -> list[BM25Hit]:
        if self._tokens is None or self._kb_id is None:
            raise RuntimeError("BM25 index is not loaded.")
        query_tokens = tokenize_for_bm25(query)
        scores = _bm25_scores(self._tokens, query_tokens)
        ranked = sorted(
            enumerate(scores),
            key=lambda item: (-item[1], item[0]),
        )
        return [
            BM25Hit(self._chunks[index], float(score))
            for index, score in ranked[:top_k]
            if score > 0
        ]


def _bm25_scores(corpus: list[list[str]], query: list[str]) -> list[float]:
    """Okapi BM25 scoring compatible with rank-bm25 defaults."""
    if not corpus:
        return []
    document_frequency: dict[str, int] = {}
    lengths = [len(document) for document in corpus]
    for document in corpus:
        for token in set(document):
            document_frequency[token] = document_frequency.get(token, 0) + 1
    average_length = sum(lengths) / len(lengths) if lengths else 0.0
    scores: list[float] = []
    for document, length in zip(corpus, lengths, strict=True):
        term_counts = {token: document.count(token) for token in set(document)}
        score = 0.0
        for token in query:
            frequency = term_counts.get(token, 0)
            if frequency == 0:
                continue
            idf = math.log(
                1.0
                + (len(corpus) - document_frequency.get(token, 0) + 0.5)
                / (document_frequency.get(token, 0) + 0.5)
            )
            denominator = frequency + 1.5 * (1.0 - 0.75 + 0.75 * length / average_length)
            score += idf * frequency * 2.5 / denominator
        scores.append(score)
    return scores


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)

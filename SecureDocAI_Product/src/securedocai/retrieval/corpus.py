"""Typed loading and fingerprinting of the canonical chunk corpus."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from securedocai.domain.models import Chunk, ExtractionMethod

_LEGAL_ABBREVIATIONS = (
    (r"\bart\.\s*(\d+)", r"Article \1"),
    (r"\bsec\.\s*(\d+)", r"Section \1"),
    (r"\bcl\.\s*(\d+)", r"Clause \1"),
    (r"\bsub-sec\.\s*(\d+)", r"Sub-Section \1"),
    (r"\bpt\.\s*(\d+)", r"Part \1"),
    (r"\bsch\.\s*(\d+)", r"Schedule \1"),
)


def normalize_query(query: str) -> str:
    """Canonicalize legal references before semantic and keyword search."""
    normalized = re.sub(r"[ \t]+", " ", query.strip())
    for pattern, replacement in _LEGAL_ABBREVIATIONS:
        normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)
    normalized = re.sub(
        r"\b(Article|Section|Clause|Sub-Section|Part|Schedule|Amendment)-(\w+)\b",
        r"\1 \2",
        normalized,
        flags=re.IGNORECASE,
    )
    normalized = re.sub(
        r"\b(Article|Section|Clause|Part|Schedule|Amendment)(\d+)\b",
        r"\1 \2",
        normalized,
        flags=re.IGNORECASE,
    )
    return normalized


def corpus_fingerprint(path: Path) -> str:
    """Return a stable SHA-256 fingerprint for the canonical corpus bytes."""
    digest = hashlib.sha256()
    if path.exists():
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def load_chunks(path: Path, kb_id: str) -> list[Chunk]:
    """Load and validate chunks belonging to one KB."""
    chunks: list[Chunk] = []
    if not path.exists():
        return chunks
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            payload = json.loads(line)
            if payload["kb_id"] != kb_id:
                raise ValueError("chunk belongs to another Knowledge Base")
            chunks.append(
                Chunk(
                    chunk_id=str(payload["chunk_id"]),
                    document_id=str(payload["document_id"]),
                    kb_id=kb_id,
                    text=str(payload["text"]),
                    source=str(payload["source"]),
                    page=payload.get("page"),
                    extraction_method=ExtractionMethod(payload["extraction_method"]),
                    start_index=int(payload["start_index"]),
                )
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid chunk record at line {line_number}.") from exc
    return chunks

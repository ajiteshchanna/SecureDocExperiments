"""Focused Phase-5 retrieval primitives tests."""

from __future__ import annotations

from pathlib import Path

from securedocai.domain.models import Chunk, ExtractionMethod
from securedocai.retrieval.bm25_store import BM25Store
from securedocai.retrieval.corpus import normalize_query
from securedocai.storage.paths import ProductPaths


def _chunk(kb_id: str, chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=f"doc-{chunk_id}",
        kb_id=kb_id,
        text=text,
        source=f"{chunk_id}.txt",
        page=None,
        extraction_method=ExtractionMethod.TEXT,
        start_index=0,
    )


def test_normalize_query_expands_legal_references() -> None:
    assert normalize_query("  Art. 21   and Article-22 ") == "Article 21 and Article 22"


def test_bm25_is_persisted_reloadable_and_kb_scoped(tmp_path: Path) -> None:
    paths = ProductPaths(data_root=tmp_path)
    store = BM25Store(paths)
    chunks = [_chunk("kb-a", "a", "Article 21 applies")]
    store.build("kb-a", chunks, "fingerprint-a")

    reloaded = BM25Store(paths)
    reloaded.load("kb-a", chunks, "fingerprint-a")

    hits = reloaded.search("Article 21")
    assert [hit.chunk.chunk_id for hit in hits] == ["a"]
    assert not paths.kb_bm25_index_file("kb-b").exists()

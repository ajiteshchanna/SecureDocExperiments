"""Fixed E5 hybrid retrieval orchestration."""

from __future__ import annotations

from dataclasses import dataclass

from securedocai.app.service import RetrievalServiceProtocol
from securedocai.config import FAISS_TOP_K, RERANKER_TOP_K, RRF_K, ProductSettings
from securedocai.domain.errors import (
    IndexManifestMismatchError,
    IndexStaleError,
    KnowledgeBaseNotReadyError,
)
from securedocai.domain.models import Chunk, KnowledgeBaseStatus, ProcessingJob, RetrievedChunk
from securedocai.retrieval.bm25_store import BM25Hit, BM25Store
from securedocai.retrieval.corpus import corpus_fingerprint, load_chunks, normalize_query
from securedocai.retrieval.embeddings import EmbeddingService
from securedocai.retrieval.faiss_store import FAISSHit, FAISSStore
from securedocai.retrieval.manifest import IndexManifest, load_manifest, save_manifest
from securedocai.retrieval.reranker import BGEReranker
from securedocai.storage.metadata_store import MetadataStore
from securedocai.storage.paths import ProductPaths


@dataclass(frozen=True)
class IndexBuildResult:
    kb_id: str
    chunk_count: int
    embedding_dimension: int


class ProductRetrievalService(RetrievalServiceProtocol):
    """Builds and queries isolated FAISS/BM25/BGE product indexes."""

    def __init__(
        self,
        paths: ProductPaths,
        embeddings: EmbeddingService | None = None,
        reranker: BGEReranker | None = None,
    ) -> None:
        self.paths = paths
        self.metadata = MetadataStore(paths)
        self.embeddings = embeddings or EmbeddingService(model_path=paths.embedding_model_dir)
        self.faiss = FAISSStore(paths, self.embeddings)
        self.bm25 = BM25Store(paths)
        self.reranker = reranker or BGEReranker(model_path=paths.reranker_model_dir)

    def build_indexes(self, kb_id: str) -> IndexBuildResult:
        knowledge_base = self.metadata.load_kb(kb_id)
        if knowledge_base.status is KnowledgeBaseStatus.BUILDING:
            raise KnowledgeBaseNotReadyError(kb_id, knowledge_base.status.value)
        self.metadata.save_state(kb_id, KnowledgeBaseStatus.BUILDING)
        try:
            chunks_path = self.paths.kb_chunks_file(kb_id)
            chunks = load_chunks(chunks_path, kb_id)
            fingerprint = corpus_fingerprint(chunks_path)
            dimension = self.faiss.build(kb_id, chunks)
            self.bm25.build(kb_id, chunks, fingerprint)
            manifest = IndexManifest.create(
                kb_id,
                fingerprint,
                len(chunks),
                dimension,
                ProductSettings.algorithm_fingerprint(),
            )
            save_manifest(self.paths, manifest)
        except Exception as exc:
            self.metadata.save_state(
                kb_id,
                KnowledgeBaseStatus.FAILED,
                last_error=str(exc),
            )
            raise
        self.metadata.save_state(kb_id, KnowledgeBaseStatus.READY)
        return IndexBuildResult(kb_id, len(chunks), dimension)

    def retrieve(
        self,
        kb_id: str,
        query: str,
        job: ProcessingJob | None = None,
    ) -> list[RetrievedChunk]:
        kb = self.metadata.load_kb(kb_id)
        if kb.status != KnowledgeBaseStatus.READY:
            raise KnowledgeBaseNotReadyError(kb_id, kb.status.value)
        chunks_path = self.paths.kb_chunks_file(kb_id)
        chunks = load_chunks(chunks_path, kb_id)
        fingerprint = corpus_fingerprint(chunks_path)
        manifest = load_manifest(self.paths, kb_id)
        if manifest.kb_id != kb_id:
            raise IndexManifestMismatchError(kb_id, "manifest KB mismatch")
        if manifest.corpus_fingerprint != fingerprint or manifest.chunk_count != len(chunks):
            raise IndexStaleError(kb_id)
        if manifest.algorithm_fingerprint != ProductSettings.algorithm_fingerprint():
            raise IndexManifestMismatchError(kb_id, "algorithm fingerprint mismatch")
        normalized_query = normalize_query(query)
        semantic = self.faiss.search(kb_id, normalized_query, FAISS_TOP_K)
        self.bm25.load(kb_id, chunks, fingerprint)
        keyword = self.bm25.search(normalized_query)
        candidates = _rrf_merge(semantic, keyword)
        reranked = self.reranker.rerank(normalized_query, candidates, RERANKER_TOP_K)
        return [
            RetrievedChunk(
                chunk_id=item.chunk.chunk_id,
                document_id=item.chunk.document_id,
                kb_id=item.chunk.kb_id,
                text=item.chunk.text,
                display_source=item.chunk.source,
                page=item.chunk.page,
                extraction_method=item.chunk.extraction_method,
                start_index=item.chunk.start_index,
                normalized_bge_score=item.score,
                final_rank=rank,
            )
            for rank, item in enumerate(reranked, 1)
        ]


def _rrf_merge(
    semantic: list[FAISSHit],
    keyword: list[BM25Hit],
) -> list[tuple[Chunk, float]]:
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for rank, semantic_hit in enumerate(semantic, 1):
        chunk = semantic_hit.chunk
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1 / (RRF_K + rank)
        chunks[chunk.chunk_id] = chunk
    for rank, keyword_hit in enumerate(keyword, 1):
        chunk = keyword_hit.chunk
        scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1 / (RRF_K + rank)
        chunks[chunk.chunk_id] = chunk
    ranked = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [(chunks[chunk_id], scores[chunk_id]) for chunk_id in ranked]

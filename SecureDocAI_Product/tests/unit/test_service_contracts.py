"""
Phase 1 Unit Tests — Application service contracts.

Tests:
3. Service contracts can be imported.
   - All service protocol ABCs are importable.
   - They are abstract (cannot be instantiated directly).
   - Concrete subclasses that implement all abstract methods are accepted.
"""

from __future__ import annotations

import abc
from typing import Iterator, Optional

import pytest

from securedocai.app.service import (
    GenerationServiceProtocol,
    IngestionServiceProtocol,
    JobServiceProtocol,
    KnowledgeBaseServiceProtocol,
    RAGServiceProtocol,
    RetrievalServiceProtocol,
)
from securedocai.domain.models import (
    Answer,
    Document,
    ExtractionMethod,
    KnowledgeBase,
    KnowledgeBaseStatus,
    ProcessingJob,
    RetrievedChunk,
)


# ---------------------------------------------------------------------------
# ABCs cannot be instantiated directly
# ---------------------------------------------------------------------------


class TestServiceProtocolsAreAbstract:
    def test_kb_service_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            KnowledgeBaseServiceProtocol()  # type: ignore[abstract]

    def test_ingestion_service_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            IngestionServiceProtocol()  # type: ignore[abstract]

    def test_retrieval_service_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            RetrievalServiceProtocol()  # type: ignore[abstract]

    def test_generation_service_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            GenerationServiceProtocol()  # type: ignore[abstract]

    def test_job_service_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            JobServiceProtocol()  # type: ignore[abstract]

    def test_rag_service_is_abstract(self) -> None:
        with pytest.raises(TypeError):
            RAGServiceProtocol()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# Concrete minimal implementations are accepted
# ---------------------------------------------------------------------------


class _StubKBService(KnowledgeBaseServiceProtocol):
    def create(self, name: str) -> KnowledgeBase:
        return KnowledgeBase.create(name=name)

    def get(self, kb_id: str) -> KnowledgeBase:
        return KnowledgeBase(kb_id=kb_id, name="stub")

    def list_all(self) -> list[KnowledgeBase]:
        return []

    def rename(self, kb_id: str, new_name: str) -> KnowledgeBase:
        return KnowledgeBase(kb_id=kb_id, name=new_name)

    def delete(self, kb_id: str) -> None:
        pass

    def update_status(self, kb_id: str, status: KnowledgeBaseStatus) -> None:
        pass


class _StubIngestionService(IngestionServiceProtocol):
    def ingest_document(self, kb_id: str, file_path: str, job: ProcessingJob) -> Document:
        return Document.create(
            kb_id=kb_id,
            original_filename="test.pdf",
            stored_filename="test_safe.pdf",
            file_size_bytes=1024,
            content_hash="a" * 64,
        )


class _StubRetrievalService(RetrievalServiceProtocol):
    def retrieve(
        self, kb_id: str, query: str, job: Optional[ProcessingJob] = None
    ) -> list[RetrievedChunk]:
        return []


class _StubGenerationService(GenerationServiceProtocol):
    def generate(
        self,
        query: str,
        context: list[RetrievedChunk],
        job: Optional[ProcessingJob] = None,
    ) -> Answer:
        return Answer(
            query=query,
            kb_id="kb",
            phi3_answer="answer",
            mistral_answer="answer",
        )


class _StubJobService(JobServiceProtocol):
    def create_job(self, kb_id: str, job_type: str) -> ProcessingJob:
        return ProcessingJob.create(kb_id=kb_id, job_type=job_type)

    def get_job(self, job_id: str) -> ProcessingJob:
        return ProcessingJob.create(kb_id="kb", job_type="test")

    def update_progress(self, job_id: str, current_item: int, total_items: int, stage: str) -> None:
        pass

    def mark_running(self, job_id: str) -> ProcessingJob:
        job = ProcessingJob.create(kb_id="kb", job_type="test")
        from securedocai.domain.models import JobStatus
        job.status = JobStatus.RUNNING
        return job

    def mark_completed(self, job_id: str) -> ProcessingJob:
        job = ProcessingJob.create(kb_id="kb", job_type="test")
        from securedocai.domain.models import JobStatus
        job.status = JobStatus.COMPLETED
        return job

    def mark_failed(self, job_id: str, error_code: str, error_message: str) -> ProcessingJob:
        job = ProcessingJob.create(kb_id="kb", job_type="test")
        from securedocai.domain.models import JobStatus
        job.status = JobStatus.FAILED
        return job

    def request_cancellation(self, job_id: str) -> None:
        pass

    def is_cancellation_requested(self, job_id: str) -> bool:
        return False

    def list_active_jobs(self, kb_id: Optional[str] = None) -> list[ProcessingJob]:
        return []

    def iter_events(self, job_id: str) -> Iterator[dict]:
        return iter([])


class _StubRAGService(RAGServiceProtocol):
    def query(self, kb_id: str, question: str, job: Optional[ProcessingJob] = None) -> Answer:
        return Answer(
            query=question,
            kb_id=kb_id,
            phi3_answer="stub answer",
            mistral_answer="stub answer",
        )


class TestConcreteImplementationsAccepted:
    def test_stub_kb_service(self) -> None:
        svc = _StubKBService()
        kb = svc.create("Test KB")
        assert kb.name == "Test KB"
        assert svc.list_all() == []

    def test_stub_ingestion_service(self) -> None:
        svc = _StubIngestionService()
        job = ProcessingJob.create(kb_id="kb-1", job_type="ingest")
        doc = svc.ingest_document(kb_id="kb-1", file_path="/some/file.pdf", job=job)
        assert doc.kb_id == "kb-1"

    def test_stub_retrieval_service(self) -> None:
        svc = _StubRetrievalService()
        results = svc.retrieve(kb_id="kb-1", query="What is Article 21?")
        assert isinstance(results, list)
        # Contract: empty list is valid (no results); items must be RetrievedChunk when present
        assert all(isinstance(r, RetrievedChunk) for r in results)

    def test_stub_generation_service_returns_correct_shape(self) -> None:
        svc = _StubGenerationService()
        result = svc.generate(query="What is Article 21?", context=[])
        assert result.phi3_answer == "answer"
        assert result.mistral_answer == "answer"
        assert result.selected is None  # V1 contract: never selects a winner

    def test_stub_job_service(self) -> None:
        svc = _StubJobService()
        job = svc.create_job(kb_id="kb-1", job_type="ingest")
        assert job.kb_id == "kb-1"
        assert not svc.is_cancellation_requested(job.job_id)
        assert svc.list_active_jobs() == []

    def test_stub_rag_service_returns_answer(self) -> None:
        svc = _StubRAGService()
        ans = svc.query(kb_id="kb-1", question="What is Article 21?")
        assert isinstance(ans, Answer)
        assert ans.selected is None  # V1 contract preserved in stub

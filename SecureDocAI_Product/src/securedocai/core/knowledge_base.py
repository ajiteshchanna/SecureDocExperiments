"""Persistent, isolated Knowledge Base lifecycle management."""

from __future__ import annotations

import shutil
import threading
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from securedocai.domain.errors import (
    KnowledgeBaseError,
    KnowledgeBaseLockedError,
)
from securedocai.domain.models import (
    Document,
    DocumentStatus,
    ExtractionMethod,
    JobStatus,
    KnowledgeBase,
    KnowledgeBaseStatus,
    ProcessingJob,
)
from securedocai.storage.metadata_store import MetadataStore
from securedocai.storage.paths import ProductPaths


class CorpusBuilder(Protocol):
    """Phase-4 seam for a service that regenerates the canonical corpus."""

    def ingest(
        self,
        kb_id: str,
        file_paths: Iterable[str | Path],
        job: ProcessingJob,
    ) -> list[Document]:
        """Build product-owned document, extraction, and chunk artifacts."""


class KnowledgeBaseService:
    """Creates and manages independent product-owned Knowledge Bases."""

    def __init__(self, paths: ProductPaths) -> None:
        self.paths = paths
        self.metadata = MetadataStore(paths)
        self._lock = threading.RLock()

    def create(self, name: str) -> KnowledgeBase:
        with self._lock:
            knowledge_base = KnowledgeBase.create(name)
            self.paths.ensure_all()
            self.metadata.save_kb(knowledge_base)
            self.metadata.save_state(knowledge_base.kb_id, knowledge_base.status)
            return knowledge_base

    def get(self, kb_id: str) -> KnowledgeBase:
        with self._lock:
            return self.metadata.load_kb(kb_id)

    def select(self, kb_id: str) -> KnowledgeBase:
        """Validate and return a persisted KB for application selection."""
        return self.get(kb_id)

    def list_all(self) -> list[KnowledgeBase]:
        with self._lock:
            return self.metadata.list_kbs()

    def rename(self, kb_id: str, new_name: str) -> KnowledgeBase:
        with self._lock:
            knowledge_base = self.get(kb_id)
            self._ensure_mutable(knowledge_base)
            normalized_name = new_name.strip()
            if not normalized_name:
                raise KnowledgeBaseError(
                    kb_id, "Knowledge Base name must not be empty.", "INVALID_KB_NAME"
                )
            knowledge_base.name = normalized_name
            knowledge_base.updated_at = _now()
            self.metadata.save_kb(knowledge_base)
            return knowledge_base

    def delete(self, kb_id: str) -> None:
        with self._lock:
            knowledge_base = self.get(kb_id)
            self._ensure_mutable(knowledge_base)
            try:
                shutil.rmtree(self.paths.kb_root(kb_id))
            except OSError as exc:
                raise KnowledgeBaseError(
                    kb_id,
                    "Knowledge Base data could not be deleted.",
                    "KB_DELETE_FAILED",
                    exc,
                ) from exc

    def set_status(
        self,
        kb_id: str,
        status: KnowledgeBaseStatus,
        *,
        last_error: str | None = None,
        job: ProcessingJob | None = None,
    ) -> KnowledgeBase:
        with self._lock:
            knowledge_base = self.get(kb_id)
            knowledge_base.status = status
            knowledge_base.last_error = last_error
            knowledge_base.updated_at = _now()
            self.metadata.save_kb(knowledge_base)
            self.metadata.save_state(
                kb_id,
                status,
                last_error=last_error,
                job_id=job.job_id if job else None,
                job_status=job.status.value if job else None,
            )
            return knowledge_base

    def rebuild(
        self,
        kb_id: str,
        file_paths: Iterable[str | Path],
        ingestion_service: CorpusBuilder,
        job: ProcessingJob | None = None,
    ) -> list[Document]:
        """Regenerate the canonical corpus without claiming retrieval readiness."""
        with self._lock:
            knowledge_base = self.get(kb_id)
            self._ensure_mutable(knowledge_base)
            active_job = job or ProcessingJob.create(kb_id, "rebuild")
            self.begin_job(active_job)
        try:
            documents = ingestion_service.ingest(kb_id, file_paths, active_job)
            self.finish_job(active_job, success=True)
            return documents
        except Exception as exc:
            self.finish_job(active_job, success=False, error_message=str(exc))
            raise

    def begin_job(self, job: ProcessingJob) -> None:
        """Persist a job's running state without performing indexing."""
        with self._lock:
            knowledge_base = self.get(job.kb_id)
            if knowledge_base.status == KnowledgeBaseStatus.BUILDING:
                raise KnowledgeBaseLockedError(job.kb_id)
            job.status = JobStatus.RUNNING
            job.started_at = _now()
            self.set_status(job.kb_id, KnowledgeBaseStatus.BUILDING, job=job)

    def finish_job(
        self,
        job: ProcessingJob,
        *,
        success: bool,
        error_message: str | None = None,
    ) -> None:
        with self._lock:
            self._ensure_job_kb(job)
            job.status = JobStatus.COMPLETED if success else JobStatus.FAILED
            job.completed_at = _now()
            job.error_message = error_message
            status = KnowledgeBaseStatus.NEEDS_REBUILD if success else KnowledgeBaseStatus.FAILED
            self.set_status(job.kb_id, status, last_error=error_message, job=job)

    def document_count(self, kb_id: str) -> int:
        return sum(
            document.status not in (DocumentStatus.FAILED, DocumentStatus.SKIPPED)
            for document in self.documents(kb_id)
        )

    def documents(self, kb_id: str) -> list[Document]:
        self.get(kb_id)
        root = self.paths.kb_root(kb_id) / "documents"
        documents: list[Document] = []
        for metadata_path in sorted(root.glob("*/document.json")):
            documents.append(_document_from_json(metadata_path.read_text(encoding="utf-8")))
        return documents

    def refresh_document_count(self, kb_id: str) -> KnowledgeBase:
        with self._lock:
            knowledge_base = self.get(kb_id)
            knowledge_base.document_count = self.document_count(kb_id)
            knowledge_base.updated_at = _now()
            self.metadata.save_kb(knowledge_base)
            return knowledge_base

    def _ensure_job_kb(self, job: ProcessingJob) -> None:
        self.get(job.kb_id)

    @staticmethod
    def _ensure_mutable(knowledge_base: KnowledgeBase) -> None:
        if knowledge_base.status == KnowledgeBaseStatus.BUILDING:
            raise KnowledgeBaseLockedError(knowledge_base.kb_id)


def _now() -> datetime:
    return datetime.now(UTC)


def _document_from_json(content: str) -> Document:
    import json

    payload = json.loads(content)
    return Document(
        document_id=payload["document_id"],
        kb_id=payload["kb_id"],
        original_filename=payload["original_filename"],
        stored_filename=payload["stored_filename"],
        file_extension=payload["file_extension"],
        file_size_bytes=payload["file_size_bytes"],
        content_hash=payload["content_hash"],
        status=DocumentStatus(payload["status"]),
        uploaded_at=datetime.fromisoformat(payload["uploaded_at"]),
        processed_at=(
            datetime.fromisoformat(payload["processed_at"])
            if payload.get("processed_at")
            else None
        ),
        page_count=payload.get("page_count"),
        chunk_count=payload.get("chunk_count"),
        extraction_method=(
            ExtractionMethod(payload["extraction_method"])
            if payload.get("extraction_method")
            else None
        ),
        error_message=payload.get("error_message"),
        warnings=payload.get("warnings", []),
    )

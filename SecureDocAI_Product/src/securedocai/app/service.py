"""
SecureDocAI — Application service contracts (Phase 1).

This module defines the *interfaces* (abstract base classes) that Phase 1
establishes as the product's application boundary.  Concrete implementations
are added in later phases without changing the contracts.

DESIGN RATIONALE
----------------
- Each service interface is a thin ABC with documented method signatures.
- No ML imports, no concrete logic, no cross-service dependencies.
- Later phases plug in:
    IngestionService    → Phase 3 (document loaders, chunking, OCR)
    KnowledgeBaseService → Phase 4 (KB lifecycle, metadata, indexing)
    RetrievalService    → Phase 5 (FAISS + BM25 + RRF)
    RerankingService    → Phase 6 (BGE)
    GenerationService   → Phase 7 (Phi-3 + Mistral via Ollama)
    ConfidenceService   → Phase 8 (EBCS)
    RAGService          → Phase 9 (end-to-end orchestration)
    JobService          → Phase 4+ (background job lifecycle)

The service contracts here cover the concepts that Phase 1 actually needs in
order to establish the boundary and write meaningful import/contract tests.
"""

from __future__ import annotations

import abc
from typing import Iterator, Optional

from securedocai.domain.models import (
    Answer,
    Document,
    JobStatus,
    KnowledgeBase,
    KnowledgeBaseStatus,
    ProcessingJob,
    RetrievedChunk,
)


# ---------------------------------------------------------------------------
# Knowledge Base service interface
# ---------------------------------------------------------------------------


class KnowledgeBaseServiceProtocol(abc.ABC):
    """
    Manages the lifecycle of all local Knowledge Bases.

    Responsibilities:
    - Create, rename, select, and delete KBs.
    - Track KB status and readiness.
    - Guard against concurrent mutations (locking).
    - Coordinate index rebuilds and status transitions.
    """

    @abc.abstractmethod
    def create(self, name: str) -> KnowledgeBase:
        """
        Create a new, empty Knowledge Base with the given display name.

        Parameters
        ----------
        name:
            Human-readable name; must be non-empty after stripping whitespace.

        Returns
        -------
        KnowledgeBase
            The newly created KB in ``EMPTY`` status.

        Raises
        ------
        ValueError
            If *name* is empty or blank.
        """

    @abc.abstractmethod
    def get(self, kb_id: str) -> KnowledgeBase:
        """
        Retrieve the current state of a Knowledge Base.

        Raises
        ------
        KnowledgeBaseNotFoundError
            If no KB with *kb_id* exists.
        """

    @abc.abstractmethod
    def list_all(self) -> list[KnowledgeBase]:
        """Return all known Knowledge Bases, ordered by creation time."""

    @abc.abstractmethod
    def rename(self, kb_id: str, new_name: str) -> KnowledgeBase:
        """
        Rename a Knowledge Base.

        Raises
        ------
        KnowledgeBaseNotFoundError
            If *kb_id* does not exist.
        KnowledgeBaseLockedError
            If the KB is currently being processed.
        ValueError
            If *new_name* is empty.
        """

    @abc.abstractmethod
    def delete(self, kb_id: str) -> None:
        """
        Permanently delete a Knowledge Base and all its data.

        Raises
        ------
        KnowledgeBaseNotFoundError
            If *kb_id* does not exist.
        KnowledgeBaseLockedError
            If the KB is currently being processed.
        """

    @abc.abstractmethod
    def update_status(self, kb_id: str, status: KnowledgeBaseStatus) -> None:
        """Persist a status transition for the given KB."""


# ---------------------------------------------------------------------------
# Ingestion service interface
# ---------------------------------------------------------------------------


class IngestionServiceProtocol(abc.ABC):
    """
    Accepts document files and produces chunks ready for indexing.

    Implemented in Phase 3.  The interface is declared here so Phase-1 tests
    can verify that the service contract is importable and well-typed.
    """

    @abc.abstractmethod
    def ingest_document(
        self,
        kb_id: str,
        file_path: str,
        job: ProcessingJob,
    ) -> Document:
        """
        Extract and chunk a single document file.

        Parameters
        ----------
        kb_id:
            Target Knowledge Base identifier.
        file_path:
            Absolute path to the uploaded document (PDF, DOCX, or TXT).
        job:
            The processing job tracking this operation (for progress updates).

        Returns
        -------
        Document
            A fully populated document record in ``READY`` status with
            chunk_count, page_count, and extraction_method set.

        Raises
        ------
        DocumentValidationError
            If the file is of an unsupported type, exceeds size limits,
            or cannot be read.
        DocumentProcessingError
            If extraction or chunking fails.
        DuplicateDocumentError
            If the file content (by hash) already exists in the KB.
        JobCancelledError
            If the job was cancelled before completion.
        """


# ---------------------------------------------------------------------------
# Retrieval service interface
# ---------------------------------------------------------------------------


class RetrievalServiceProtocol(abc.ABC):
    """
    Executes the fixed E5 hybrid retrieval pipeline for a ready KB.

    Implemented in Phase 5 (FAISS + BM25 + RRF) and extended in Phase 6 (BGE).
    """

    @abc.abstractmethod
    def retrieve(
        self,
        kb_id: str,
        query: str,
        job: Optional[ProcessingJob] = None,
    ) -> list[RetrievedChunk]:
        """
        Run FAISS top-6, BM25 top-4, RRF merge, deduplication, and BGE top-4.

        Parameters
        ----------
        kb_id:
            Must be in ``READY`` status.
        query:
            Raw user question; normalisation is applied internally.
        job:
            Optional job for cancellation checkpoints.

        Returns
        -------
        list[RetrievedChunk]
            Up to 4 reranked chunks, each carrying ``chunk_id``,
            ``document_id``, ``kb_id``, ``text``, ``display_source``,
            ``page``, ``extraction_method``, ``start_index``,
            ``normalized_bge_score``, and ``final_rank``.

        Raises
        ------
        KnowledgeBaseNotReadyError
            If the KB is not in ``READY`` status.
        KnowledgeBaseNotFoundError
            If *kb_id* does not exist.
        """


# ---------------------------------------------------------------------------
# Generation service interface
# ---------------------------------------------------------------------------


class GenerationServiceProtocol(abc.ABC):
    """
    Sends the bounded context to Phi-3 (primary) and Mistral (secondary).

    Implemented in Phase 7.  ``selected`` is always ``None`` in V1; the
    product does not algorithmically pick one model's output over the other.
    """

    @abc.abstractmethod
    def generate(
        self,
        query: str,
        context: list[RetrievedChunk],
        job: Optional[ProcessingJob] = None,
    ) -> Answer:
        """
        Generate answers from both models and return the combined result.

        Returns
        -------
        Answer
            Separate Phi-3 and Mistral outputs with ``selected`` left as
            ``None``.  Confidence and citation fields remain for later phases.

        Raises
        ------
        GenerationError
            If *both* models fail.  A partial failure (one model succeeds)
            is represented via ``model_status`` rather than an exception.
        """


# ---------------------------------------------------------------------------
# Job service interface
# ---------------------------------------------------------------------------


class JobServiceProtocol(abc.ABC):
    """
    Manages background processing job lifecycle.

    Implemented in Phase 4.  Phase 1 defines the contract so tests can verify
    the job state-machine transitions without needing a real executor.
    """

    @abc.abstractmethod
    def create_job(self, kb_id: str, job_type: str) -> ProcessingJob:
        """Create and persist a new QUEUED job."""

    @abc.abstractmethod
    def get_job(self, job_id: str) -> ProcessingJob:
        """
        Retrieve a job by ID.

        Raises
        ------
        JobError
            If *job_id* does not exist.
        """

    @abc.abstractmethod
    def update_progress(
        self,
        job_id: str,
        current_item: int,
        total_items: int,
        stage: str,
    ) -> None:
        """Persist a progress update for a running job."""

    @abc.abstractmethod
    def mark_running(self, job_id: str) -> ProcessingJob:
        """Transition a QUEUED job to RUNNING."""

    @abc.abstractmethod
    def mark_completed(self, job_id: str) -> ProcessingJob:
        """Transition a RUNNING job to COMPLETED."""

    @abc.abstractmethod
    def mark_failed(self, job_id: str, error_code: str, error_message: str) -> ProcessingJob:
        """Transition a job to FAILED with structured error information."""

    @abc.abstractmethod
    def request_cancellation(self, job_id: str) -> None:
        """Signal that the job should stop at the next cancellation checkpoint."""

    @abc.abstractmethod
    def is_cancellation_requested(self, job_id: str) -> bool:
        """
        Return True if cancellation has been requested for this job.

        Implementations should call this at safe checkpoints (between files,
        pages, or batches) rather than in tight loops.
        """

    @abc.abstractmethod
    def list_active_jobs(self, kb_id: Optional[str] = None) -> list[ProcessingJob]:
        """Return all QUEUED or RUNNING jobs, optionally filtered by KB."""

    @abc.abstractmethod
    def iter_events(self, job_id: str) -> Iterator[dict]:
        """
        Yield progress events for a job as they arrive.

        Each event is a dict with at least: ``job_id``, ``status``,
        ``current_item``, ``total_items``, ``stage``.

        Qt compatibility note
        ---------------------
        This iterator-based interface is **not** directly compatible with the
        Qt event loop.  A PySide6 concrete implementation must bridge this
        stream to a ``Signal`` rather than consuming the iterator directly
        from a UI thread.  The recommended pattern is:

        .. code-block:: python

            class JobWorker(QThread):
                progress = Signal(JobProgressEvent)

                def run(self) -> None:
                    for event in self.job_service.iter_events(self.job_id):
                        self.progress.emit(JobProgressEvent(**event))

        The core application layer (this service) must remain Qt-free.
        The signal bridge lives entirely in the UI layer.
        """


# ---------------------------------------------------------------------------
# RAG service interface (orchestration boundary — Phase 9)
# ---------------------------------------------------------------------------


class RAGServiceProtocol(abc.ABC):
    """
    Orchestrates the complete fixed E5 pipeline for a user query.

    Implemented in Phase 9.  Declared here so Phase 1 validates the full
    service contract boundary without requiring any ML code.
    """

    @abc.abstractmethod
    def query(
        self,
        kb_id: str,
        question: str,
        job: Optional[ProcessingJob] = None,
    ) -> Answer:
        """
        Run the full E5 RAG pipeline and return a complete Answer.

        Steps (frozen, never configurable at runtime):
        1. Validate KB readiness.
        2. Normalize query.
        3. FAISS top-6 + BM25 top-4.
        4. RRF merge + deduplication.
        5. BGE rerank → top-4.
        6. Build bounded context.
        7. Generate with Phi-3 and Mistral.
        8. Compute EBCS confidence.
        9. Assemble Answer with sources and citations.

        Returns
        -------
        Answer
            A complete Answer object.  Even on partial generation failure
            the Answer is returned (with failure flags set) rather than
            raising an exception, so the UI can show partial results.

        Raises
        ------
        KnowledgeBaseNotReadyError
            If the KB is not ready.
        ValueError
            If *question* is empty.
        """

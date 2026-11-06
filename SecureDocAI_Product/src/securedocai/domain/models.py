"""
SecureDocAI — Domain models (Phase 1).

These are the clean product-level typed data classes that represent the core
concepts of the application.  They carry NO research-specific fields (no
experiment IDs, no E1–E7 labels, no Qdrant references).

All models use Python dataclasses with typed fields and explicit default
factories so they can be instantiated and validated without any ML dependency.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class ExtractionMethod(str, Enum):
    """How page text was obtained from a document."""

    TEXT = "text"  # Direct PDF text layer / DOCX / TXT parsing
    OCR = "ocr"    # Tesseract OCR fallback for scanned pages


class DocumentStatus(str, Enum):
    """Lifecycle state of a single document within a Knowledge Base."""

    PENDING = "pending"        # Uploaded but not yet processed
    PROCESSING = "processing"  # Actively being extracted / chunked
    READY = "ready"            # Extraction and chunking succeeded
    FAILED = "failed"          # Processing failed; see error_message
    SKIPPED = "skipped"        # Duplicate content; processing was bypassed


class KnowledgeBaseStatus(str, Enum):
    """Overall readiness state of a Knowledge Base."""

    EMPTY = "empty"            # No documents have been added yet
    BUILDING = "building"      # Index construction in progress
    READY = "ready"            # FAISS + BM25 indexes built; queries allowed
    NEEDS_REBUILD = "needs_rebuild"  # Documents changed; indexes stale
    FAILED = "failed"          # Last build attempt failed


class JobStatus(str, Enum):
    """State machine for background processing jobs."""

    QUEUED = "queued"
    RUNNING = "running"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ConfidenceLevel(str, Enum):
    """EBCS evidence-confidence classification thresholds (frozen E5 values)."""

    HIGH = "HIGH"      # >= 75 %
    MEDIUM = "MEDIUM"  # >= 50 % and < 75 %
    LOW = "LOW"        # < 50 %


# ---------------------------------------------------------------------------
# Core domain models
# ---------------------------------------------------------------------------


@dataclass
class KnowledgeBase:
    """
    A self-contained, locally-stored document collection with its own indexes.

    Each KB has a stable UUID, a human-readable display name, its own on-disk
    directory structure, and a status that governs whether queries are allowed.
    """

    kb_id: str
    """Stable UUID string.  Never changes after creation."""

    name: str
    """User-visible display name.  May be renamed."""

    status: KnowledgeBaseStatus = KnowledgeBaseStatus.EMPTY

    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    schema_version: str = "1"
    """Incremented when the on-disk KB layout changes and migration is required."""

    document_count: int = 0
    """Number of documents in a READY or PENDING state (not FAILED/SKIPPED)."""

    last_error: Optional[str] = None
    """Human-safe summary of the most recent build/query failure."""

    @classmethod
    def create(cls, name: str) -> "KnowledgeBase":
        """Factory: create a new KB with a fresh UUID."""
        name = name.strip()
        if not name:
            raise ValueError("Knowledge Base name must not be empty.")
        return cls(kb_id=str(uuid.uuid4()), name=name)

    @property
    def is_queryable(self) -> bool:
        """True only when the KB has built indexes and can serve queries."""
        return self.status == KnowledgeBaseStatus.READY


@dataclass
class Document:
    """
    A single file that has been added to a Knowledge Base.

    Tracks provenance (original filename, content hash, size) and per-document
    processing status so one corrupted file never blocks others.
    """

    document_id: str
    """Stable UUID string."""

    kb_id: str
    """Parent Knowledge Base ID."""

    original_filename: str
    """The filename as supplied by the user (display only)."""

    stored_filename: str
    """Safe, collision-free filename used on disk."""

    file_extension: str
    """Lower-case extension: '.pdf', '.docx', or '.txt'."""

    file_size_bytes: int
    """Original file size used for validation and display."""

    content_hash: str
    """SHA-256 hex digest of the raw file bytes; used for duplicate detection."""

    status: DocumentStatus = DocumentStatus.PENDING

    uploaded_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    processed_at: Optional[datetime] = None

    page_count: Optional[int] = None
    """Set after successful extraction."""

    chunk_count: Optional[int] = None
    """Set after successful chunking."""

    extraction_method: Optional[ExtractionMethod] = None
    """Set after extraction; None until processing completes."""

    error_message: Optional[str] = None
    """User-safe error detail when status == FAILED."""

    warnings: list[str] = field(default_factory=list)
    """Non-fatal extraction warnings (e.g., encoding fallback, OCR page failures)."""

    @classmethod
    def create(
        cls,
        kb_id: str,
        original_filename: str,
        stored_filename: str,
        file_size_bytes: int,
        content_hash: str,
    ) -> "Document":
        """Factory: create a new pending document record."""
        ext = "." + original_filename.rsplit(".", 1)[-1].lower() if "." in original_filename else ""
        return cls(
            document_id=str(uuid.uuid4()),
            kb_id=kb_id,
            original_filename=original_filename,
            stored_filename=stored_filename,
            file_extension=ext,
            file_size_bytes=file_size_bytes,
            content_hash=content_hash,
        )


@dataclass
class Chunk:
    """
    A single text segment produced by legal-aware chunking of a Document page.

    Metadata is preserved end-to-end so citations reference the exact source
    passage.  chunk_id is a stable cross-process string (not Python hash()).
    """

    chunk_id: str
    """Stable UUID string — safe to persist and compare across processes."""

    document_id: str
    kb_id: str

    text: str
    """The raw chunk text.  Never empty after chunking validation."""

    source: str
    """Display filename — carried verbatim from the document record."""

    page: Optional[int]
    """1-based page number; None for DOCX/TXT when page is unavailable."""

    extraction_method: ExtractionMethod

    start_index: int
    """Character offset within the page/document text where this chunk begins."""

    @classmethod
    def create(
        cls,
        document_id: str,
        kb_id: str,
        text: str,
        source: str,
        page: Optional[int],
        extraction_method: ExtractionMethod,
        start_index: int,
    ) -> "Chunk":
        """Factory: create a chunk with a fresh UUID."""
        text = text.strip()
        if not text:
            raise ValueError("Chunk text must not be empty or whitespace-only.")
        return cls(
            chunk_id=str(uuid.uuid4()),
            document_id=document_id,
            kb_id=kb_id,
            text=text,
            source=source,
            page=page,
            extraction_method=extraction_method,
            start_index=start_index,
        )


@dataclass
class Source:
    """
    A citation record derived from a final-ranked evidence chunk.

    Sources are generated from the BGE-reranked top-4 context chunks and
    linked to the Answer.  They are never fabricated from generated text.
    """

    document_id: str
    chunk_id: str

    display_filename: str
    """User-visible filename shown in the UI citation card."""

    page: Optional[int]
    """1-based page number; None when unavailable (DOCX section, TXT)."""

    extraction_method: ExtractionMethod

    final_rank: int
    """1-based position in the final reranked evidence list (1 = most relevant)."""

    normalized_bge_score: float
    """BGE reranker score normalized to [0, 1] using BGE min-max normalization."""

    evidence_preview: str
    """Short text excerpt (≤ 200 chars) for UI display — not the full chunk."""


@dataclass
class RetrievedChunk:
    """
    A single evidence chunk returned by the retrieval pipeline.

    This is the typed carrier for the output of the complete E5 retrieval
    sequence: FAISS top-6 + BM25 top-4 → RRF merge → deduplication →
    BGE reranking → final top-4.

    Each ``RetrievedChunk`` represents one item in that final top-4 list.
    It carries all metadata needed by:
      - the context builder (text, display_source)
      - the citation assembler (document_id, chunk_id, page, extraction_method)
      - the EBCS confidence calculator (normalized_bge_score)
      - the UI source card (display_source, page, evidence_preview)

    E5 source audit
    ---------------
    The E1 ``_rerank()`` function returns ``list[(LangChain Document,
    normalized_score)]`` where each Document carries::

        page_content            → text
        metadata["source"]      → display_source
        metadata["page"]        → page  (1-based int)
        metadata["extraction"]  → extraction_method ("text" | "ocr")
        metadata["chunk_id"]    → int index (product uses UUID string instead)
        metadata["start_index"] → char offset from LangChain splitter

    ``normalized_bge_score`` is the BGE min-max-normalized float in [0, 1].
    ``final_rank`` is the 1-based position in the returned list (1 = best).

    The product uses UUID ``chunk_id`` strings (not sequential ints) for
    cross-process stability.  ``document_id`` links back to the ``Document``
    record so citations can join to the KB metadata store.
    """

    chunk_id: str
    """Stable UUID string — matches the Chunk.chunk_id stored in chunks.jsonl."""

    document_id: str
    """Parent Document UUID — used to join to Document records and KB metadata."""

    kb_id: str

    text: str
    """The full chunk text as it was indexed."""

    display_source: str
    """Original filename for UI display (e.g. 'constitution.pdf')."""

    page: Optional[int]
    """1-based page number; None when unavailable (DOCX, TXT)."""

    extraction_method: ExtractionMethod
    """How the text was extracted from the original document."""

    start_index: int
    """Character offset within the source page/document where this chunk begins."""

    normalized_bge_score: float
    """
    BGE min-max-normalized reranker score in [0, 1].

    Computed in the reranking stage::

        span = max_score - min_score
        normalized = (raw - min_score) / span  if span > 1e-9  else 1.0
    """

    final_rank: int
    """
    1-based position in the final reranked result list (1 = most relevant).
    At most 4 items are returned by the E5 pipeline (RERANKER_TOP_K = 4).
    """


@dataclass
class Answer:
    """
    The complete response to a user query against a Knowledge Base.

    Carries both model outputs (Phi-3 primary, Mistral secondary), the evidence
    sources, and EBCS confidence.  'selected' is always None in V1; the product
    does not algorithmically pick one model's answer over the other.
    """

    query: str
    kb_id: str

    phi3_answer: Optional[str]
    """Generated text from the Phi-3 primary model; None on generation failure."""

    mistral_answer: Optional[str]
    """Generated text from the Mistral secondary model; None on generation failure."""

    selected: None = None
    """Explicitly None.  V1 does not select or merge model outputs."""

    sources: list[Source] = field(default_factory=list)
    """Final evidence citations (up to 4) from which the answer was generated."""

    confidence_score: Optional[float] = None
    """EBCS percentage [0, 100]; None when no positive BGE scores exist."""

    confidence_level: Optional[ConfidenceLevel] = None
    """HIGH / MEDIUM / LOW classification; None when confidence is unavailable."""

    confidence_unavailable: bool = False
    """True when no positive normalized scores exist and EBCS cannot be computed."""

    phi3_failed: bool = False
    mistral_failed: bool = False

    model_status: dict[str, object] = field(default_factory=dict)
    """Provider-level status information (model name, latency, error codes)."""

    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


# ---------------------------------------------------------------------------
# Job model
# ---------------------------------------------------------------------------


@dataclass
class ProcessingJob:
    """
    Tracks a background processing job (ingestion, index build, generation).

    Jobs move through a defined state machine: QUEUED → RUNNING → COMPLETED
    (or FAILED or CANCELLED).  Progress is expressed as (current_item,
    total_items, stage_label) so the UI can display meaningful progress.
    """

    job_id: str
    """Stable UUID string."""

    kb_id: str
    """Knowledge Base this job operates on."""

    job_type: str
    """Human-readable type label, e.g. 'ingest', 'build_index', 'query'."""

    status: JobStatus = JobStatus.QUEUED

    current_item: int = 0
    total_items: int = 0
    stage: str = ""
    """Current processing stage description, e.g. 'Extracting page 3 of 10'."""

    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    error_code: Optional[str] = None
    error_message: Optional[str] = None
    """User-safe error summary; never contains raw tracebacks."""

    @classmethod
    def create(cls, kb_id: str, job_type: str) -> "ProcessingJob":
        """Factory: create a new queued job."""
        return cls(job_id=str(uuid.uuid4()), kb_id=kb_id, job_type=job_type)

    @property
    def is_terminal(self) -> bool:
        """True when the job has reached a final state and will not progress."""
        return self.status in (
            JobStatus.COMPLETED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        )

    @property
    def progress_fraction(self) -> Optional[float]:
        """Completion fraction [0.0, 1.0] or None when total is unknown."""
        if self.total_items > 0:
            return min(self.current_item / self.total_items, 1.0)
        return None

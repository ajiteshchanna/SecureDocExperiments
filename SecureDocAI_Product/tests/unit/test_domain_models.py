"""
Phase 1 Unit Tests — Domain model instantiation and validation.

Tests:
2. Domain models can be instantiated and validated.

Covers: KnowledgeBase, Document, Chunk, Source, Answer, ProcessingJob,
        all Enum values, and error classes.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest

from securedocai.domain.errors import (
    ConfigurationError,
    DocumentProcessingError,
    DocumentValidationError,
    DuplicateDocumentError,
    GenerationError,
    IndexCorruptedError,
    IndexManifestMismatchError,
    JobCancelledError,
    JobError,
    KBIndexError,
    KnowledgeBaseLockedError,
    KnowledgeBaseNotFoundError,
    KnowledgeBaseNotReadyError,
    ModelNotAvailableError,
    PathError,
    SecureDocAIError,
)
from securedocai.domain.models import (
    Answer,
    Chunk,
    ConfidenceLevel,
    Document,
    DocumentStatus,
    ExtractionMethod,
    JobStatus,
    KnowledgeBase,
    KnowledgeBaseStatus,
    ProcessingJob,
    Source,
)


# ---------------------------------------------------------------------------
# Enum value sanity checks
# ---------------------------------------------------------------------------


class TestEnums:
    def test_extraction_method_values(self) -> None:
        assert ExtractionMethod.TEXT.value == "text"
        assert ExtractionMethod.OCR.value == "ocr"

    def test_document_status_values(self) -> None:
        statuses = {s.value for s in DocumentStatus}
        assert statuses == {"pending", "processing", "ready", "failed", "skipped"}

    def test_knowledge_base_status_values(self) -> None:
        statuses = {s.value for s in KnowledgeBaseStatus}
        assert "empty" in statuses
        assert "ready" in statuses
        assert "building" in statuses
        assert "needs_rebuild" in statuses
        assert "failed" in statuses

    def test_job_status_values(self) -> None:
        statuses = {s.value for s in JobStatus}
        assert statuses == {"queued", "running", "cancelling", "completed", "failed", "cancelled"}

    def test_confidence_level_values(self) -> None:
        assert ConfidenceLevel.HIGH.value == "HIGH"
        assert ConfidenceLevel.MEDIUM.value == "MEDIUM"
        assert ConfidenceLevel.LOW.value == "LOW"


# ---------------------------------------------------------------------------
# KnowledgeBase
# ---------------------------------------------------------------------------


class TestKnowledgeBase:
    def test_create_factory_generates_uuid(self) -> None:
        kb = KnowledgeBase.create(name="Legal Documents")
        assert kb.name == "Legal Documents"
        # Must be a valid UUID
        uuid.UUID(kb.kb_id)

    def test_create_strips_whitespace(self) -> None:
        kb = KnowledgeBase.create(name="  My KB  ")
        assert kb.name == "My KB"

    def test_create_empty_name_raises(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            KnowledgeBase.create(name="")

    def test_create_whitespace_only_name_raises(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            KnowledgeBase.create(name="   ")

    def test_default_status_is_empty(self) -> None:
        kb = KnowledgeBase.create(name="Test KB")
        assert kb.status == KnowledgeBaseStatus.EMPTY

    def test_is_queryable_only_when_ready(self) -> None:
        kb = KnowledgeBase.create(name="Test KB")
        assert not kb.is_queryable
        kb.status = KnowledgeBaseStatus.READY
        assert kb.is_queryable

    def test_timestamps_are_set(self) -> None:
        kb = KnowledgeBase.create(name="Test KB")
        assert isinstance(kb.created_at, datetime)
        assert isinstance(kb.updated_at, datetime)
        assert kb.created_at.tzinfo is not None  # timezone-aware

    def test_two_kbs_have_different_ids(self) -> None:
        kb1 = KnowledgeBase.create(name="KB One")
        kb2 = KnowledgeBase.create(name="KB Two")
        assert kb1.kb_id != kb2.kb_id

    def test_schema_version_is_string(self) -> None:
        kb = KnowledgeBase.create(name="Test KB")
        assert isinstance(kb.schema_version, str)


# ---------------------------------------------------------------------------
# Document
# ---------------------------------------------------------------------------


class TestDocument:
    def _make_doc(self) -> Document:
        return Document.create(
            kb_id="kb-001",
            original_filename="report.pdf",
            stored_filename="report_abc123.pdf",
            file_size_bytes=1024 * 512,
            content_hash="a" * 64,
        )

    def test_create_sets_pending_status(self) -> None:
        doc = self._make_doc()
        assert doc.status == DocumentStatus.PENDING

    def test_create_extracts_extension(self) -> None:
        doc = self._make_doc()
        assert doc.file_extension == ".pdf"

    def test_create_generates_uuid(self) -> None:
        doc = self._make_doc()
        uuid.UUID(doc.document_id)

    def test_docx_extension_parsed(self) -> None:
        doc = Document.create(
            kb_id="kb-001",
            original_filename="contract.DOCX",
            stored_filename="contract_safe.docx",
            file_size_bytes=2048,
            content_hash="b" * 64,
        )
        assert doc.file_extension == ".docx"

    def test_no_extension_file(self) -> None:
        doc = Document.create(
            kb_id="kb-001",
            original_filename="README",
            stored_filename="README_safe",
            file_size_bytes=100,
            content_hash="c" * 64,
        )
        assert doc.file_extension == ""

    def test_optional_fields_are_none_by_default(self) -> None:
        doc = self._make_doc()
        assert doc.page_count is None
        assert doc.chunk_count is None
        assert doc.extraction_method is None
        assert doc.error_message is None
        assert doc.processed_at is None

    def test_warnings_default_to_empty_list(self) -> None:
        doc = self._make_doc()
        assert doc.warnings == []

    def test_two_docs_have_different_ids(self) -> None:
        doc1 = self._make_doc()
        doc2 = self._make_doc()
        assert doc1.document_id != doc2.document_id


# ---------------------------------------------------------------------------
# Chunk
# ---------------------------------------------------------------------------


class TestChunk:
    def test_create_factory(self) -> None:
        chunk = Chunk.create(
            document_id="doc-001",
            kb_id="kb-001",
            text="Article 21 guarantees right to life.",
            source="constitution.pdf",
            page=3,
            extraction_method=ExtractionMethod.TEXT,
            start_index=0,
        )
        assert chunk.text == "Article 21 guarantees right to life."
        assert chunk.page == 3
        assert chunk.extraction_method == ExtractionMethod.TEXT
        uuid.UUID(chunk.chunk_id)

    def test_create_strips_whitespace(self) -> None:
        chunk = Chunk.create(
            document_id="doc-001",
            kb_id="kb-001",
            text="   some text   ",
            source="doc.pdf",
            page=1,
            extraction_method=ExtractionMethod.TEXT,
            start_index=0,
        )
        assert chunk.text == "some text"

    def test_create_empty_text_raises(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            Chunk.create(
                document_id="doc-001",
                kb_id="kb-001",
                text="   ",
                source="doc.pdf",
                page=1,
                extraction_method=ExtractionMethod.TEXT,
                start_index=0,
            )

    def test_page_can_be_none(self) -> None:
        chunk = Chunk.create(
            document_id="doc-001",
            kb_id="kb-001",
            text="Section 2 content.",
            source="agreement.docx",
            page=None,
            extraction_method=ExtractionMethod.TEXT,
            start_index=100,
        )
        assert chunk.page is None

    def test_ocr_extraction_method(self) -> None:
        chunk = Chunk.create(
            document_id="doc-001",
            kb_id="kb-001",
            text="Scanned text from page.",
            source="scan.pdf",
            page=2,
            extraction_method=ExtractionMethod.OCR,
            start_index=0,
        )
        assert chunk.extraction_method == ExtractionMethod.OCR

    def test_unique_ids(self) -> None:
        def make() -> Chunk:
            return Chunk.create(
                document_id="d",
                kb_id="k",
                text="text",
                source="s.pdf",
                page=1,
                extraction_method=ExtractionMethod.TEXT,
                start_index=0,
            )
        assert make().chunk_id != make().chunk_id


# ---------------------------------------------------------------------------
# Source
# ---------------------------------------------------------------------------


class TestSource:
    def test_source_can_be_instantiated(self) -> None:
        src = Source(
            document_id="doc-001",
            chunk_id="chunk-001",
            display_filename="contract.pdf",
            page=5,
            extraction_method=ExtractionMethod.TEXT,
            final_rank=1,
            normalized_bge_score=0.87,
            evidence_preview="The party agrees to...",
        )
        assert src.final_rank == 1
        assert 0.0 <= src.normalized_bge_score <= 1.0

    def test_page_can_be_none(self) -> None:
        src = Source(
            document_id="doc-001",
            chunk_id="chunk-001",
            display_filename="agreement.docx",
            page=None,
            extraction_method=ExtractionMethod.TEXT,
            final_rank=2,
            normalized_bge_score=0.71,
            evidence_preview="As agreed by both parties...",
        )
        assert src.page is None


# ---------------------------------------------------------------------------
# Answer
# ---------------------------------------------------------------------------


class TestAnswer:
    def test_answer_instantiates(self) -> None:
        ans = Answer(
            query="What is Article 21?",
            kb_id="kb-001",
            phi3_answer="Article 21 protects the right to life.",
            mistral_answer="Article 21 guarantees life and liberty.",
        )
        assert ans.selected is None  # Always None in V1
        assert ans.sources == []
        assert not ans.phi3_failed
        assert not ans.mistral_failed

    def test_selected_is_always_none(self) -> None:
        """V1 contract: the product never selects one model over the other."""
        ans = Answer(
            query="Test",
            kb_id="kb-001",
            phi3_answer="answer A",
            mistral_answer="answer B",
        )
        assert ans.selected is None

    def test_partial_failure_flags(self) -> None:
        ans = Answer(
            query="Test",
            kb_id="kb-001",
            phi3_answer="answer",
            mistral_answer=None,
            mistral_failed=True,
        )
        assert ans.mistral_failed
        assert not ans.phi3_failed

    def test_confidence_unavailable_flag(self) -> None:
        ans = Answer(
            query="Test",
            kb_id="kb-001",
            phi3_answer=None,
            mistral_answer=None,
            confidence_unavailable=True,
        )
        assert ans.confidence_unavailable
        assert ans.confidence_score is None

    def test_high_confidence_level(self) -> None:
        ans = Answer(
            query="Test",
            kb_id="kb-001",
            phi3_answer="answer",
            mistral_answer="answer",
            confidence_score=82.5,
            confidence_level=ConfidenceLevel.HIGH,
        )
        assert ans.confidence_level == ConfidenceLevel.HIGH

    def test_timestamp_is_timezone_aware(self) -> None:
        ans = Answer(
            query="Test",
            kb_id="kb-001",
            phi3_answer="x",
            mistral_answer="y",
        )
        assert ans.created_at.tzinfo is not None


# ---------------------------------------------------------------------------
# ProcessingJob
# ---------------------------------------------------------------------------


class TestProcessingJob:
    def test_create_factory(self) -> None:
        job = ProcessingJob.create(kb_id="kb-001", job_type="ingest")
        assert job.status == JobStatus.QUEUED
        uuid.UUID(job.job_id)
        assert job.kb_id == "kb-001"
        assert job.job_type == "ingest"

    def test_is_terminal_queued(self) -> None:
        job = ProcessingJob.create(kb_id="kb-001", job_type="build_index")
        assert not job.is_terminal

    def test_is_terminal_completed(self) -> None:
        job = ProcessingJob.create(kb_id="kb-001", job_type="build_index")
        job.status = JobStatus.COMPLETED
        assert job.is_terminal

    def test_is_terminal_failed(self) -> None:
        job = ProcessingJob.create(kb_id="kb-001", job_type="build_index")
        job.status = JobStatus.FAILED
        assert job.is_terminal

    def test_is_terminal_cancelled(self) -> None:
        job = ProcessingJob.create(kb_id="kb-001", job_type="query")
        job.status = JobStatus.CANCELLED
        assert job.is_terminal

    def test_progress_fraction_unknown_when_total_zero(self) -> None:
        job = ProcessingJob.create(kb_id="kb-001", job_type="ingest")
        assert job.progress_fraction is None

    def test_progress_fraction_calculated(self) -> None:
        job = ProcessingJob.create(kb_id="kb-001", job_type="ingest")
        job.current_item = 3
        job.total_items = 10
        assert job.progress_fraction == pytest.approx(0.3)

    def test_progress_fraction_capped_at_one(self) -> None:
        job = ProcessingJob.create(kb_id="kb-001", job_type="ingest")
        job.current_item = 15
        job.total_items = 10
        assert job.progress_fraction == pytest.approx(1.0)

    def test_unique_ids(self) -> None:
        j1 = ProcessingJob.create(kb_id="kb-001", job_type="ingest")
        j2 = ProcessingJob.create(kb_id="kb-001", job_type="ingest")
        assert j1.job_id != j2.job_id


# ---------------------------------------------------------------------------
# Error class tests
# ---------------------------------------------------------------------------


class TestErrors:
    def test_base_error_attributes(self) -> None:
        err = SecureDocAIError("Something went wrong.", error_code="TEST_CODE")
        assert err.message == "Something went wrong."
        assert err.error_code == "TEST_CODE"
        assert err.cause is None
        assert str(err) == "Something went wrong."

    def test_kb_not_found_error(self) -> None:
        err = KnowledgeBaseNotFoundError(kb_id="abc-123")
        assert err.kb_id == "abc-123"
        assert err.error_code == "KB_NOT_FOUND"
        assert isinstance(err, Exception)

    def test_kb_not_ready_error(self) -> None:
        err = KnowledgeBaseNotReadyError(kb_id="kb-1", current_status="building")
        assert "building" in err.message
        assert err.error_code == "KB_NOT_READY"

    def test_kb_locked_error(self) -> None:
        err = KnowledgeBaseLockedError(kb_id="kb-1")
        assert err.error_code == "KB_LOCKED"

    def test_document_validation_error(self) -> None:
        err = DocumentValidationError(
            document_id="doc-1",
            message="Unsupported extension.",
        )
        assert err.document_id == "doc-1"

    def test_document_processing_error_with_cause(self) -> None:
        cause = IOError("disk full")
        err = DocumentProcessingError(
            document_id="doc-1",
            message="Could not write chunk.",
            cause=cause,
        )
        assert err.cause is cause

    def test_duplicate_document_error(self) -> None:
        err = DuplicateDocumentError(document_id="doc-new", existing_document_id="doc-old")
        assert err.existing_document_id == "doc-old"
        assert err.error_code == "DUPLICATE_DOCUMENT"

    def test_index_corrupted_error(self) -> None:
        err = IndexCorruptedError(kb_id="kb-1", detail="bad magic bytes")
        assert "bad magic bytes" in err.message
        assert err.error_code == "INDEX_CORRUPTED"

    def test_index_manifest_mismatch_error(self) -> None:
        err = IndexManifestMismatchError(kb_id="kb-1")
        assert err.error_code == "INDEX_MANIFEST_MISMATCH"

    def test_model_not_available_error(self) -> None:
        err = ModelNotAvailableError(model_name="BAAI/bge-reranker-base")
        assert "BAAI/bge-reranker-base" in err.message
        assert err.error_code == "MODEL_NOT_AVAILABLE"

    def test_generation_error(self) -> None:
        err = GenerationError(model_name="phi3", message="Ollama timeout.")
        assert err.error_code == "GENERATION_ERROR"

    def test_job_cancelled_error(self) -> None:
        err = JobCancelledError(job_id="job-1")
        assert err.error_code == "JOB_CANCELLED"

    def test_path_error(self) -> None:
        err = PathError(path="C:/bad/path", detail="not writable")
        assert "C:/bad/path" in err.message
        assert err.error_code == "PATH_ERROR"
        # Verify error_code is set correctly by the superclass chain (not post-hoc)
        assert isinstance(err, SecureDocAIError)

    def test_kb_index_error_does_not_shadow_builtin(self) -> None:
        """
        KBIndexError must NOT be Python's built-in IndexError.

        The rename from IndexError → KBIndexError prevents confusing catch-all
        bugs.  This test documents and enforces that invariant.
        """
        err = IndexCorruptedError(kb_id="kb-1")
        # Must inherit from our product base
        assert isinstance(err, KBIndexError)
        assert isinstance(err, SecureDocAIError)
        # Must NOT accidentally be Python's built-in IndexError
        assert not isinstance(err, IndexError), (
            "KBIndexError must not inherit from Python's built-in IndexError. "
            "The product exception was renamed to avoid this exact collision."
        )

    def test_configuration_error(self) -> None:
        err = ConfigurationError(message="Log level must be DEBUG|INFO|WARNING|ERROR.")
        assert err.error_code == "CONFIGURATION_ERROR"

    def test_all_errors_inherit_from_base(self) -> None:
        errors_to_check = [
            KnowledgeBaseNotFoundError("kb"),
            KnowledgeBaseNotReadyError("kb", "building"),
            KnowledgeBaseLockedError("kb"),
            DocumentValidationError("doc", "bad file"),
            DocumentProcessingError("doc", "failed"),
            DuplicateDocumentError("doc", "doc-old"),
            IndexCorruptedError("kb"),
            IndexManifestMismatchError("kb"),
            ModelNotAvailableError("phi3"),
            GenerationError("phi3", "timeout"),
            JobCancelledError("job"),
            PathError("C:/x"),
            ConfigurationError("bad config"),
        ]
        for err in errors_to_check:
            assert isinstance(err, SecureDocAIError), (
                f"{type(err).__name__} does not inherit from SecureDocAIError"
            )
            assert isinstance(err, Exception)

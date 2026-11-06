"""
SecureDocAI — Domain errors (Phase 1).

Structured, product-level exceptions with error codes and user-safe messages.
All errors carry a stage label so logs and UI can display where in the pipeline
a failure occurred without exposing raw tracebacks.

Usage::

    raise DocumentValidationError(
        document_id="abc",
        message="File extension '.jpg' is not supported in V1.",
        error_code="UNSUPPORTED_EXTENSION",
    )
"""

from __future__ import annotations

from typing import Optional


# ---------------------------------------------------------------------------
# Base product error
# ---------------------------------------------------------------------------


class SecureDocAIError(Exception):
    """
    Base class for all product-level errors.

    All subclasses must provide a user-safe ``message`` that can be displayed
    in the UI without leaking internal paths, stack traces, or raw exception
    text.  Attach technical details via the ``cause`` attribute for logging.
    """

    def __init__(
        self,
        message: str,
        error_code: str = "UNKNOWN_ERROR",
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.cause = cause

    def __repr__(self) -> str:  # pragma: no cover
        return f"{type(self).__name__}(code={self.error_code!r}, message={self.message!r})"


# ---------------------------------------------------------------------------
# Knowledge Base errors
# ---------------------------------------------------------------------------


class KnowledgeBaseError(SecureDocAIError):
    """Errors related to Knowledge Base lifecycle."""

    def __init__(
        self,
        kb_id: str,
        message: str,
        error_code: str = "KB_ERROR",
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message=message, error_code=error_code, cause=cause)
        self.kb_id = kb_id


class KnowledgeBaseNotFoundError(KnowledgeBaseError):
    """The requested Knowledge Base does not exist."""

    def __init__(self, kb_id: str) -> None:
        super().__init__(
            kb_id=kb_id,
            message=f"Knowledge Base '{kb_id}' was not found.",
            error_code="KB_NOT_FOUND",
        )


class KnowledgeBaseNotReadyError(KnowledgeBaseError):
    """A query was attempted against a KB whose indexes are not ready."""

    def __init__(self, kb_id: str, current_status: str) -> None:
        super().__init__(
            kb_id=kb_id,
            message=(
                f"Knowledge Base '{kb_id}' is not ready for queries "
                f"(current status: {current_status}). "
                "Please wait for indexing to complete or rebuild the Knowledge Base."
            ),
            error_code="KB_NOT_READY",
        )


class KnowledgeBaseLockedError(KnowledgeBaseError):
    """A mutating operation was attempted while the KB is being modified."""

    def __init__(self, kb_id: str) -> None:
        super().__init__(
            kb_id=kb_id,
            message=(
                f"Knowledge Base '{kb_id}' is currently being processed. "
                "Please wait for the current job to finish before making changes."
            ),
            error_code="KB_LOCKED",
        )


# ---------------------------------------------------------------------------
# Document errors
# ---------------------------------------------------------------------------


class DocumentError(SecureDocAIError):
    """Errors related to a single document within a Knowledge Base."""

    def __init__(
        self,
        document_id: str,
        message: str,
        error_code: str = "DOCUMENT_ERROR",
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message=message, error_code=error_code, cause=cause)
        self.document_id = document_id


class DocumentValidationError(DocumentError):
    """The supplied file cannot be accepted (bad extension, size, or path)."""

    def __init__(
        self,
        document_id: str,
        message: str,
        error_code: str = "DOCUMENT_VALIDATION_ERROR",
    ) -> None:
        super().__init__(document_id=document_id, message=message, error_code=error_code)


class DocumentProcessingError(DocumentError):
    """Extraction or chunking of the document failed."""

    def __init__(
        self,
        document_id: str,
        message: str,
        error_code: str = "DOCUMENT_PROCESSING_ERROR",
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(
            document_id=document_id,
            message=message,
            error_code=error_code,
            cause=cause,
        )


class DuplicateDocumentError(DocumentError):
    """The same content (by hash) already exists in the Knowledge Base."""

    def __init__(self, document_id: str, existing_document_id: str) -> None:
        super().__init__(
            document_id=document_id,
            message=(
                "This file's content already exists in the Knowledge Base "
                f"(existing document: '{existing_document_id}'). "
                "Duplicate content was skipped."
            ),
            error_code="DUPLICATE_DOCUMENT",
        )
        self.existing_document_id = existing_document_id


# ---------------------------------------------------------------------------
# Index / storage errors
# ---------------------------------------------------------------------------


class KBIndexError(SecureDocAIError):
    """
    Errors related to FAISS or BM25 index lifecycle.

    Named ``KBIndexError`` (not ``IndexError``) to avoid shadowing Python's
    built-in ``IndexError``, which would cause confusing catch-all bugs in any
    module that imports both.
    """

    def __init__(
        self,
        kb_id: str,
        message: str,
        error_code: str = "INDEX_ERROR",
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message=message, error_code=error_code, cause=cause)
        self.kb_id = kb_id


class IndexCorruptedError(KBIndexError):
    """The on-disk index is invalid or incompatible and must be rebuilt."""

    def __init__(self, kb_id: str, detail: str = "") -> None:
        msg = (
            f"The index for Knowledge Base '{kb_id}' is corrupted or incompatible"
            + (f": {detail}" if detail else ".")
            + " Please rebuild the Knowledge Base."
        )
        super().__init__(kb_id=kb_id, message=msg, error_code="INDEX_CORRUPTED")


class IndexNotFoundError(KBIndexError):
    """A required per-KB retrieval index does not exist."""

    def __init__(self, kb_id: str, detail: str = "") -> None:
        msg = f"No retrieval index exists for Knowledge Base '{kb_id}'"
        if detail:
            msg += f": {detail}"
        super().__init__(kb_id=kb_id, message=msg + ".", error_code="INDEX_NOT_FOUND")


class IndexStaleError(KBIndexError):
    """The persisted index does not match the current canonical corpus."""

    def __init__(self, kb_id: str) -> None:
        super().__init__(
            kb_id=kb_id,
            message=(
                f"The retrieval index for Knowledge Base '{kb_id}' is stale. "
                "Rebuild the Knowledge Base before querying."
            ),
            error_code="INDEX_STALE",
        )


class IndexManifestMismatchError(KBIndexError):
    """The index was built with different settings and cannot be used."""

    def __init__(self, kb_id: str, detail: str = "") -> None:
        msg = (
            f"Knowledge Base '{kb_id}' index was built with incompatible settings"
            + (f": {detail}" if detail else ".")
            + " A rebuild is required."
        )
        super().__init__(kb_id=kb_id, message=msg, error_code="INDEX_MANIFEST_MISMATCH")


# ---------------------------------------------------------------------------
# Model / generation errors
# ---------------------------------------------------------------------------


class ModelError(SecureDocAIError):
    """Errors related to ML model loading or inference."""

    def __init__(
        self,
        model_name: str,
        message: str,
        error_code: str = "MODEL_ERROR",
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message=message, error_code=error_code, cause=cause)
        self.model_name = model_name


class ModelNotAvailableError(ModelError):
    """A required model is not cached locally."""

    def __init__(self, model_name: str, detail: str | None = None) -> None:
        message = (
            f"Model '{model_name}' is not available in the local cache. "
            f"{detail} " if detail else
            f"Model '{model_name}' is not available in the local cache. "
        ) + "Please provision the model before running the application offline."
        super().__init__(
            model_name=model_name,
            message=message,
            error_code="MODEL_NOT_AVAILABLE",
        )


class ConfidenceCalculationError(SecureDocAIError):
    """Evidence confidence could not be calculated from the final scores."""

    def __init__(self, message: str, cause: Optional[BaseException] = None) -> None:
        super().__init__(
            message=message,
            error_code="CONFIDENCE_CALCULATION_ERROR",
            cause=cause,
        )


class CitationError(SecureDocAIError):
    """Final evidence could not be converted into a safe citation."""

    def __init__(self, message: str, cause: Optional[BaseException] = None) -> None:
        super().__init__(message=message, error_code="CITATION_ERROR", cause=cause)


class RetrievalError(SecureDocAIError):
    """A query could not produce usable final evidence."""

    def __init__(self, message: str, cause: Optional[BaseException] = None) -> None:
        super().__init__(message=message, error_code="RETRIEVAL_ERROR", cause=cause)


class NoEvidenceError(RetrievalError):
    """The retrieval stages returned no evidence for a valid query."""

    def __init__(self, kb_id: str) -> None:
        super().__init__(
            f"No evidence was found in Knowledge Base '{kb_id}' for this question."
        )


class GenerationError(ModelError):
    """Text generation failed for one or both models."""

    def __init__(self, model_name: str, message: str, cause: Optional[BaseException] = None) -> None:
        super().__init__(
            model_name=model_name,
            message=message,
            error_code="GENERATION_ERROR",
            cause=cause,
        )


class OllamaUnavailableError(GenerationError):
    """The configured local Ollama service cannot be reached."""

    def __init__(self, base_url: str, cause: Optional[BaseException] = None) -> None:
        super().__init__(
            "ollama",
            f"Local Ollama service is unavailable at {base_url}. Start Ollama and try again.",
            cause,
        )


class GenerationTimeoutError(GenerationError):
    """A local generation request exceeded its configured timeout."""

    def __init__(self, model_name: str, timeout_seconds: float) -> None:
        super().__init__(
            model_name,
            f"Generation with model '{model_name}' timed out after "
            f"{timeout_seconds:g} seconds.",
        )


class MalformedGenerationResponseError(GenerationError):
    """The local provider returned an invalid response payload."""

    def __init__(self, model_name: str) -> None:
        super().__init__(model_name, f"Local model '{model_name}' returned an invalid response.")


class EmptyGenerationError(GenerationError):
    """The local provider returned no answer text."""

    def __init__(self, model_name: str) -> None:
        super().__init__(model_name, f"Local model '{model_name}' returned an empty response.")


# ---------------------------------------------------------------------------
# Job errors
# ---------------------------------------------------------------------------


class JobError(SecureDocAIError):
    """Errors related to background job execution."""

    def __init__(
        self,
        job_id: str,
        message: str,
        error_code: str = "JOB_ERROR",
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message=message, error_code=error_code, cause=cause)
        self.job_id = job_id


class JobCancelledError(JobError):
    """The job was explicitly cancelled by the user."""

    def __init__(self, job_id: str) -> None:
        super().__init__(
            job_id=job_id,
            message="The processing job was cancelled.",
            error_code="JOB_CANCELLED",
        )


# ---------------------------------------------------------------------------
# Configuration / path errors
# ---------------------------------------------------------------------------


class ConfigurationError(SecureDocAIError):
    """Invalid product configuration detected at startup or path resolution."""

    def __init__(self, message: str, cause: Optional[BaseException] = None) -> None:
        super().__init__(message=message, error_code="CONFIGURATION_ERROR", cause=cause)


class PathError(ConfigurationError):
    """A required product path does not exist or is not writable."""

    def __init__(self, path: str, detail: str = "") -> None:
        msg = f"Path '{path}' is invalid or inaccessible" + (f": {detail}" if detail else ".")
        # Pass error_code directly so the superclass chain sets it correctly
        # rather than overwriting self.error_code after __init__ has run.
        SecureDocAIError.__init__(self, message=msg, error_code="PATH_ERROR")
        self.path = path

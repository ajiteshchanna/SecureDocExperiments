"""Explicit-file document ingestion and canonical corpus persistence."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from securedocai.domain.errors import (
    DocumentProcessingError,
    DocumentValidationError,
    DuplicateDocumentError,
)
from securedocai.domain.models import (
    Chunk,
    Document,
    DocumentStatus,
    ExtractionMethod,
    JobStatus,
    KnowledgeBaseStatus,
    ProcessingJob,
)
from securedocai.ingestion.chunking import chunk_pages
from securedocai.ingestion.loaders import extract_file
from securedocai.storage.metadata_store import MetadataStore
from securedocai.storage.paths import ProductPaths

logger = logging.getLogger(__name__)
_SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class ProductIngestionService:
    """Processes explicit files into one product-owned Knowledge Base."""

    def __init__(self, paths: ProductPaths) -> None:
        self.paths = paths
        self.metadata = MetadataStore(paths)

    def ingest(
        self,
        kb_id: str,
        file_paths: Iterable[str | Path],
        job: ProcessingJob | None = None,
    ) -> list[Document]:
        self.metadata.load_kb(kb_id)
        files = self._validate_request(kb_id, file_paths)
        self.paths.ensure_all()
        if job is not None:
            job.total_items = len(files)
            job.status = JobStatus.RUNNING
            job.stage = "extracting"

        documents: list[Document] = []
        try:
            existing_hashes = self._existing_hashes(kb_id)
            for index, source in enumerate(files, start=1):
                document = self._register(source, kb_id, existing_hashes)
                if document.content_hash in existing_hashes:
                    raise DuplicateDocumentError(document.document_id, "existing document")
                existing_hashes.add(document.content_hash)
                documents.append(document)
                if job is not None:
                    job.current_item = index
                    job.stage = f"extracting {source.name}"
                self._process_one(document, source)

            self._write_state(kb_id, KnowledgeBaseStatus.NEEDS_REBUILD, None)
            if job is not None:
                job.status = JobStatus.COMPLETED
                job.stage = "completed"
            return documents
        except Exception as exc:
            self._write_state(kb_id, KnowledgeBaseStatus.FAILED, str(exc))
            if job is not None:
                job.status = JobStatus.FAILED
                job.error_code = getattr(exc, "error_code", "INGESTION_FAILED")
                job.error_message = str(exc)
                job.stage = "failed"
            raise

    def _validate_request(
        self, kb_id: str, file_paths: Iterable[str | Path]
    ) -> list[Path]:
        self.paths.kb_root(kb_id)
        paths = [Path(value) for value in file_paths]
        if not paths:
            raise DocumentValidationError("", "At least one document is required.", "EMPTY_REQUEST")
        normalized: set[Path] = set()
        for path in paths:
            resolved = path.resolve()
            if resolved in normalized:
                raise DocumentValidationError(
                    path.name, "The same document was supplied more than once.", "DUPLICATE_INPUT"
                )
            normalized.add(resolved)
            if not resolved.is_file():
                raise DocumentValidationError(
                    path.name, "Document file does not exist.", "FILE_NOT_FOUND"
                )
            if resolved.stat().st_size == 0:
                raise DocumentValidationError(path.name, "Document file is empty.", "EMPTY_FILE")
            if resolved.suffix.lower() not in _SUPPORTED_EXTENSIONS:
                raise DocumentValidationError(
                    path.name, f"Unsupported document type: '{resolved.suffix or '<none>'}'.",
                    "UNSUPPORTED_EXTENSION",
                )
            if not os.access(resolved, os.R_OK):
                raise DocumentValidationError(
                    path.name, "Document file is not readable.", "FILE_NOT_READABLE"
                )
        return sorted(paths, key=lambda item: (item.name.lower(), str(item).lower()))

    def _register(self, source: Path, kb_id: str, existing_hashes: set[str]) -> Document:
        content_hash = _sha256(source)
        if content_hash in existing_hashes:
            raise DuplicateDocumentError("pending", "existing document")
        document = Document.create(
            kb_id=kb_id,
            original_filename=source.name,
            stored_filename=f"original{source.suffix.lower()}",
            file_size_bytes=source.stat().st_size,
            content_hash=content_hash,
        )
        target = (
            self.paths.kb_document_dir(kb_id, document.document_id)
            / document.stored_filename
        )
        self._atomic_copy(source, target)
        self._write_json(
            self.paths.kb_document_dir(kb_id, document.document_id) / "document.json",
            _jsonable(document),
        )
        return document

    def _process_one(self, document: Document, source: Path) -> None:
        document.status = DocumentStatus.PROCESSING
        try:
            pages = extract_file(source)
            drafts = chunk_pages(pages)
            chunks = [
                Chunk.create(
                    document_id=document.document_id,
                    kb_id=document.kb_id,
                    text=draft.text,
                    source=document.original_filename,
                    page=draft.page,
                    extraction_method=draft.extraction_method,
                    start_index=draft.start_index,
                )
                for draft in drafts
            ]
            methods = {page.extraction_method for page in pages}
            document.page_count = len(pages)
            document.chunk_count = len(chunks)
            document.extraction_method = (
                ExtractionMethod.OCR if ExtractionMethod.OCR in methods else ExtractionMethod.TEXT
            )
            document.status = DocumentStatus.READY
            self._write_json(self.paths.kb_extracted_file(document.kb_id, document.document_id), {
                "document_id": document.document_id,
                "kb_id": document.kb_id,
                "pages": [_jsonable(page) for page in pages],
            })
            self._append_chunks(document.kb_id, chunks)
            self._write_json(
                self.paths.kb_document_dir(document.kb_id, document.document_id) / "document.json",
                _jsonable(document),
            )
        except Exception as exc:
            document.status = DocumentStatus.FAILED
            document.error_message = str(exc)
            self._write_json(
                self.paths.kb_document_dir(document.kb_id, document.document_id) / "document.json",
                _jsonable(document),
            )
            if isinstance(exc, DocumentProcessingError):
                raise
            raise DocumentProcessingError(
                document.document_id,
                f"Failed to process '{document.original_filename}'.",
                "PROCESSING_FAILED",
                exc,
            ) from exc

    def _existing_hashes(self, kb_id: str) -> set[str]:
        hashes: set[str] = set()
        root = self.paths.knowledge_bases_root / kb_id
        if not root.exists():
            return hashes
        for metadata in root.glob("documents/*/document.json"):
            try:
                hashes.add(json.loads(metadata.read_text(encoding="utf-8"))["content_hash"])
            except (OSError, KeyError, json.JSONDecodeError):
                logger.warning("Ignoring unreadable document metadata: %s", metadata)
        return hashes

    def _append_chunks(self, kb_id: str, chunks: list[Chunk]) -> None:
        target = self.paths.kb_chunks_file(kb_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        existing = target.read_text(encoding="utf-8") if target.exists() else ""
        content = existing + "".join(
            json.dumps(_jsonable(chunk), sort_keys=True) + "\n" for chunk in chunks
        )
        self._atomic_text(target, content)

    def _write_state(self, kb_id: str, status: KnowledgeBaseStatus, error: str | None) -> None:
        self._write_json(self.paths.kb_state_file(kb_id), {
            "kb_id": kb_id,
            "status": status.value,
            "last_error": error,
        })

    @staticmethod
    def _write_json(path: Path, value: object) -> None:
        ProductIngestionService._atomic_text(
            path, json.dumps(value, indent=2, sort_keys=True) + "\n"
        )

    @staticmethod
    def _atomic_text(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @staticmethod
    def _atomic_copy(source: Path, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.tmp")
        try:
            shutil.copyfile(source, temporary)
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonable(value: object) -> object:
    from dataclasses import asdict, is_dataclass
    from enum import Enum

    if is_dataclass(value):
        return _jsonable(asdict(value))  # type: ignore[arg-type]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value

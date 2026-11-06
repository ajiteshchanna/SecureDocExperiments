"""Focused Phase-3 ingestion tests using dependency-free TXT fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from securedocai.core.knowledge_base import KnowledgeBaseService
from securedocai.domain.errors import (
    DocumentValidationError,
    DuplicateDocumentError,
    KnowledgeBaseNotFoundError,
)
from securedocai.domain.models import DocumentStatus, KnowledgeBaseStatus, ProcessingJob
from securedocai.ingestion.service import ProductIngestionService
from securedocai.storage.paths import ProductPaths


def _service(tmp_path: Path) -> tuple[ProductIngestionService, str]:
    paths = ProductPaths(data_root=tmp_path / "runtime")
    kb = KnowledgeBaseService(paths).create("Test KB")
    return ProductIngestionService(paths), kb.kb_id


def test_ingest_txt_persists_document_extraction_and_chunks(tmp_path: Path) -> None:
    source = tmp_path / "constitution.txt"
    source.write_text(
        "ARTICLE 21\n" + ("Every person has a right to life. " * 40),
        encoding="utf-8",
    )
    service, kb_id = _service(tmp_path)
    job = ProcessingJob.create(kb_id, "ingest")

    documents = service.ingest(kb_id, [source], job)

    document = documents[0]
    assert document.status is DocumentStatus.READY
    assert service.metadata.load_kb(kb_id).name == "Test KB"
    assert document.page_count == 1
    assert document.chunk_count and document.chunk_count >= 1
    assert job.status.value == "completed"
    assert json.loads(
        service.paths.kb_state_file(kb_id).read_text(encoding="utf-8")
    )["status"] == KnowledgeBaseStatus.NEEDS_REBUILD.value
    assert service.paths.kb_extracted_file(kb_id, document.document_id).exists()
    assert service.paths.kb_chunks_file(kb_id).exists()
    assert service.paths.kb_faiss_dir(kb_id).exists() is False
    assert service.paths.kb_bm25_dir(kb_id).exists() is False


@pytest.mark.parametrize(
    "name, content, code",
    [
        ("missing.txt", None, "FILE_NOT_FOUND"),
        ("empty.txt", "", "EMPTY_FILE"),
        ("image.png", "not an image", "UNSUPPORTED_EXTENSION"),
    ],
)
def test_ingest_rejects_invalid_files(
    tmp_path: Path, name: str, content: str | None, code: str
) -> None:
    source = tmp_path / name
    if content is not None:
        source.write_text(content, encoding="utf-8")

    service, kb_id = _service(tmp_path)
    with pytest.raises(DocumentValidationError) as error:
        service.ingest(kb_id, [source])

    assert error.value.error_code == code


def test_ingest_rejects_duplicate_input_and_existing_content(tmp_path: Path) -> None:
    source = tmp_path / "document.txt"
    source.write_text("same content", encoding="utf-8")
    service, kb_id = _service(tmp_path)

    with pytest.raises(DocumentValidationError, match="more than once"):
        service.ingest(kb_id, [source, source])
    service.ingest(kb_id, [source])
    with pytest.raises(DuplicateDocumentError):
        service.ingest(kb_id, [source])


def test_ingest_unknown_kb_does_not_create_orphan_directory(tmp_path: Path) -> None:
    paths = ProductPaths(data_root=tmp_path / "runtime")
    source = tmp_path / "document.txt"
    source.write_text("content", encoding="utf-8")

    with pytest.raises(KnowledgeBaseNotFoundError) as error:
        ProductIngestionService(paths).ingest("unknown", [source])

    assert error.value.error_code == "KB_NOT_FOUND"
    assert not paths.kb_root("unknown").exists()

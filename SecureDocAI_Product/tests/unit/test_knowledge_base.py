"""Phase-4 Knowledge Base lifecycle tests."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from securedocai.core.knowledge_base import KnowledgeBaseService
from securedocai.domain.errors import (
    KnowledgeBaseError,
    KnowledgeBaseLockedError,
    KnowledgeBaseNotFoundError,
)
from securedocai.domain.models import JobStatus, KnowledgeBaseStatus, ProcessingJob
from securedocai.ingestion.service import ProductIngestionService
from securedocai.storage.paths import ProductPaths


def _service(tmp_path: Path) -> KnowledgeBaseService:
    return KnowledgeBaseService(ProductPaths(data_root=tmp_path / "runtime"))


def test_create_persists_and_reloads_kb(tmp_path: Path) -> None:
    service = _service(tmp_path)
    created = service.create("Legal corpus")

    reloaded = KnowledgeBaseService(service.paths).get(created.kb_id)

    assert reloaded.name == "Legal corpus"
    assert reloaded.status is KnowledgeBaseStatus.EMPTY
    assert service.paths.kb_metadata_file(created.kb_id).is_file()
    assert service.paths.kb_state_file(created.kb_id).is_file()
    assert not service.paths.kb_indexes_dir(created.kb_id).exists()


def test_list_rename_select_and_restart_are_isolated(tmp_path: Path) -> None:
    service = _service(tmp_path)
    first = service.create("First")
    second = service.create("Second")

    service.rename(first.kb_id, "Renamed")
    restarted = KnowledgeBaseService(service.paths)

    assert [kb.name for kb in restarted.list_all()] == ["Renamed", "Second"]
    assert restarted.select(second.kb_id).name == "Second"
    assert restarted.get(first.kb_id).name == "Renamed"


def test_delete_removes_only_selected_kb(tmp_path: Path) -> None:
    service = _service(tmp_path)
    first = service.create("First")
    second = service.create("Second")

    service.delete(first.kb_id)

    assert not service.paths.kb_root(first.kb_id).exists()
    assert service.get(second.kb_id).name == "Second"
    with pytest.raises(KnowledgeBaseNotFoundError):
        service.get(first.kb_id)


def test_restart_preserves_ingested_documents_state_and_chunks(tmp_path: Path) -> None:
    service = _service(tmp_path)
    knowledge_base = service.create("Corpus")
    source = tmp_path / "restart.txt"
    source.write_text("restart content", encoding="utf-8")
    ProductIngestionService(service.paths).ingest(knowledge_base.kb_id, [source])

    restarted = KnowledgeBaseService(service.paths)

    assert restarted.get(knowledge_base.kb_id).status is KnowledgeBaseStatus.NEEDS_REBUILD
    assert len(restarted.documents(knowledge_base.kb_id)) == 1
    assert service.paths.kb_chunks_file(knowledge_base.kb_id).is_file()


def test_status_and_job_state_are_persisted(tmp_path: Path) -> None:
    service = _service(tmp_path)
    knowledge_base = service.create("Corpus")
    job = ProcessingJob.create(knowledge_base.kb_id, "ingestion")

    service.begin_job(job)
    assert service.get(knowledge_base.kb_id).status is KnowledgeBaseStatus.BUILDING
    assert (
        service.metadata.load_state(knowledge_base.kb_id)["job_status"]
        == JobStatus.RUNNING.value
    )

    service.finish_job(job, success=True)
    assert service.get(knowledge_base.kb_id).status is KnowledgeBaseStatus.NEEDS_REBUILD
    assert service.metadata.load_state(knowledge_base.kb_id)["status"] == "needs_rebuild"


def test_building_kb_is_locked_for_mutation(tmp_path: Path) -> None:
    service = _service(tmp_path)
    knowledge_base = service.create("Corpus")
    job = ProcessingJob.create(knowledge_base.kb_id, "ingestion")
    service.begin_job(job)

    with pytest.raises(KnowledgeBaseLockedError):
        service.rename(knowledge_base.kb_id, "Blocked")
    with pytest.raises(KnowledgeBaseLockedError):
        service.delete(knowledge_base.kb_id)
    with pytest.raises(KnowledgeBaseLockedError):
        service.begin_job(ProcessingJob.create(knowledge_base.kb_id, "index"))


def test_concurrent_creation_preserves_all_kbs(tmp_path: Path) -> None:
    service = _service(tmp_path)
    created_ids: list[str] = []

    def create(index: int) -> None:
        created_ids.append(service.create(f"KB {index}").kb_id)

    threads = [threading.Thread(target=create, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(created_ids) == 8
    assert {kb.kb_id for kb in service.list_all()} == set(created_ids)


def test_invalid_rename_is_rejected(tmp_path: Path) -> None:
    service = _service(tmp_path)
    knowledge_base = service.create("Corpus")

    with pytest.raises(KnowledgeBaseError, match="must not be empty"):
        service.rename(knowledge_base.kb_id, "  ")


def test_content_hash_duplicates_are_scoped_to_each_kb(tmp_path: Path) -> None:
    service = _service(tmp_path)
    first = service.create("First")
    second = service.create("Second")
    source = tmp_path / "shared.txt"
    source.write_text("same content", encoding="utf-8")
    ingestion = ProductIngestionService(service.paths)

    ingestion.ingest(first.kb_id, [source])
    ingestion.ingest(second.kb_id, [source])

    assert len(service.documents(first.kb_id)) == 1
    assert len(service.documents(second.kb_id)) == 1


def test_failed_job_state_survives_restart_and_can_be_recovered(tmp_path: Path) -> None:
    service = _service(tmp_path)
    knowledge_base = service.create("Corpus")
    job = ProcessingJob.create(knowledge_base.kb_id, "ingestion")

    service.finish_job(job, success=False, error_message="extract failed")
    restarted = KnowledgeBaseService(service.paths)
    assert restarted.get(knowledge_base.kb_id).status is KnowledgeBaseStatus.FAILED
    assert restarted.get(knowledge_base.kb_id).last_error == "extract failed"

    restarted.set_status(knowledge_base.kb_id, KnowledgeBaseStatus.EMPTY)
    assert restarted.get(knowledge_base.kb_id).status is KnowledgeBaseStatus.EMPTY


def test_rebuild_regenerates_corpus_without_claiming_ready(tmp_path: Path) -> None:
    service = _service(tmp_path)
    knowledge_base = service.create("Corpus")
    source = tmp_path / "rebuild.txt"
    source.write_text("rebuild content", encoding="utf-8")
    ingestion = ProductIngestionService(service.paths)

    documents = service.rebuild(knowledge_base.kb_id, [source], ingestion)

    assert len(documents) == 1
    assert service.get(knowledge_base.kb_id).status is KnowledgeBaseStatus.NEEDS_REBUILD
    assert service.paths.kb_chunks_file(knowledge_base.kb_id).exists()
    assert service.get(knowledge_base.kb_id).status is not KnowledgeBaseStatus.READY

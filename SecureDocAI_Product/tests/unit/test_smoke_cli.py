"""Tests for the temporary core smoke-test CLI wiring."""

from __future__ import annotations

from pathlib import Path

from smoke_cli import SmokeServices, run_session


class FakeKnowledgeBases:
    def __init__(self) -> None:
        self.created = False

    def list_all(self) -> list[object]:
        return []

    def create(self, name: str) -> object:
        self.created = True
        return type("KB", (), {"name": name, "kb_id": "kb-1"})()

    def get(self, kb_id: str) -> object:
        status = type("S", (), {"value": "ready"})()
        return type("KB", (), {"is_queryable": True, "status": status})()


class FakeIngestion:
    def ingest(self, kb_id: str, paths: list[Path], job: object) -> list[object]:
        return [type("Doc", (), {"chunk_count": 2})()]


class FakeRetrieval:
    def build_indexes(self, kb_id: str) -> object:
        return type("Result", (), {"chunk_count": 2, "embedding_dimension": 3})()


class FakeRag:
    def query(self, kb_id: str, question: str) -> object:
        return type(
            "Answer",
            (),
            {
                "phi3_answer": "phi3",
                "mistral_answer": "mistral",
                "confidence_unavailable": True,
                "sources": [],
            },
        )()


def test_cli_wires_ingestion_indexing_readiness_and_query(tmp_path: Path) -> None:
    document = tmp_path / "document.txt"
    document.write_text("content", encoding="utf-8")
    services = SmokeServices(
        paths=type("Paths", (), {
            "data_root": tmp_path,
            "embedding_model_dir": tmp_path / "embedding",
            "reranker_model_dir": tmp_path / "reranker",
        })(),
        knowledge_bases=FakeKnowledgeBases(),
        ingestion=FakeIngestion(),
        retrieval=FakeRetrieval(),
        rag=FakeRag(),
    )
    answers = iter([str(document), "Test KB", "What is here?", ":q"])
    output: list[str] = []

    result = run_session(services, input_fn=lambda _: next(answers), output_fn=output.append)

    assert result == 0
    assert any("Ingestion complete" in line for line in output)
    assert any("Indexing complete" in line for line in output)
    assert any("Phi-3 output" in line for line in output)
    assert any("Mistral output" in line for line in output)


def test_cli_can_exit_before_processing(tmp_path: Path) -> None:
    services = SmokeServices(
        paths=type("Paths", (), {
            "data_root": tmp_path,
            "embedding_model_dir": tmp_path / "embedding",
            "reranker_model_dir": tmp_path / "reranker",
        })(),
        knowledge_bases=FakeKnowledgeBases(),
        ingestion=FakeIngestion(),
        retrieval=FakeRetrieval(),
        rag=FakeRag(),
    )

    assert run_session(services, input_fn=lambda _: ":q", output_fn=lambda _: None) == 0

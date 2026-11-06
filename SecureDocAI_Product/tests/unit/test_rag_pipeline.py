"""Deterministic Phase 9 orchestration tests."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from securedocai.config import ProductSettings
from securedocai.core.rag_pipeline import ProductRAGService
from securedocai.domain.errors import (
    CitationError,
    ConfidenceCalculationError,
    GenerationError,
    IndexStaleError,
    KnowledgeBaseNotFoundError,
    KnowledgeBaseNotReadyError,
    NoEvidenceError,
)
from securedocai.domain.models import (
    Answer,
    ExtractionMethod,
    KnowledgeBase,
    KnowledgeBaseStatus,
    RetrievedChunk,
)
from securedocai.generation.service import ProductGenerationService


def _chunk(chunk_id: str, score: float, rank: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=f"document-{chunk_id}",
        kb_id="kb-1",
        text=f"Evidence for {chunk_id}.",
        display_source=f"{chunk_id}.txt",
        page=rank,
        extraction_method=ExtractionMethod.TEXT,
        start_index=0,
        normalized_bge_score=score,
        final_rank=rank,
    )


@dataclass
class FakeKnowledgeBases:
    status: KnowledgeBaseStatus = KnowledgeBaseStatus.READY
    missing: bool = False

    def get(self, kb_id: str) -> KnowledgeBase:
        if self.missing:
            raise KnowledgeBaseNotFoundError(kb_id)
        return KnowledgeBase(kb_id=kb_id, name="Test KB", status=self.status)


@dataclass
class FakeRetrieval:
    evidence: list[RetrievedChunk]
    calls: list[tuple[str, str]]
    error: Exception | None = None

    def retrieve(self, kb_id: str, query: str, job: object | None = None) -> list[RetrievedChunk]:
        self.calls.append((kb_id, query))
        if self.error is not None:
            raise self.error
        return self.evidence


@dataclass
class FakeGeneration:
    answer: Answer | None = None
    error: Exception | None = None
    contexts: list[list[RetrievedChunk]] | None = None

    def generate(
        self,
        query: str,
        context: list[RetrievedChunk],
        job: object | None = None,
    ) -> Answer:
        if self.error is not None:
            raise self.error
        assert self.contexts is not None
        self.contexts.append(context)
        return self.answer or Answer(query, "kb-1", "phi3", "mistral")


def _service(
    evidence: list[RetrievedChunk],
    generation: FakeGeneration | None = None,
    *,
    status: KnowledgeBaseStatus = KnowledgeBaseStatus.READY,
) -> tuple[ProductRAGService, FakeRetrieval, FakeGeneration]:
    retrieval = FakeRetrieval(evidence, [])
    generation = generation or FakeGeneration(contexts=[])
    return (
        ProductRAGService(FakeKnowledgeBases(status), retrieval, generation),
        retrieval,
        generation,
    )


def test_query_returns_answer_with_exact_final_evidence_data() -> None:
    evidence = [_chunk("final-1", 0.8, 1), _chunk("final-2", 0.6, 2)]
    service, retrieval, generation = _service(evidence)

    answer = service.query("kb-1", "What is the rule?")

    assert answer.phi3_answer == "phi3"
    assert answer.mistral_answer == "mistral"
    assert [source.chunk_id for source in answer.sources] == ["final-1", "final-2"]
    assert answer.confidence_score == 70.0
    assert answer.confidence_unavailable is False
    assert retrieval.calls == [("kb-1", "What is the rule?")]
    assert generation.contexts == [evidence]


def test_unknown_and_unready_kbs_fail_before_retrieval() -> None:
    missing_service, missing_retrieval, _ = _service([])
    missing_service.knowledge_bases = FakeKnowledgeBases(missing=True)
    with pytest.raises(KnowledgeBaseNotFoundError):
        missing_service.query("missing", "Question")
    assert missing_retrieval.calls == []

    unready_service, unready_retrieval, _ = _service([], status=KnowledgeBaseStatus.NEEDS_REBUILD)
    with pytest.raises(KnowledgeBaseNotReadyError):
        unready_service.query("kb-1", "Question")
    assert unready_retrieval.calls == []


def test_empty_query_and_empty_retrieval_fail_without_generation() -> None:
    service, _, generation = _service([])

    with pytest.raises(ValueError, match="must not be empty"):
        service.query("kb-1", "  ")
    with pytest.raises(NoEvidenceError):
        service.query("kb-1", "Question")
    assert generation.contexts == []


def test_confidence_unavailable_is_preserved() -> None:
    service, _, _ = _service([_chunk("zero", 0.0, 1), _chunk("zero-2", 0.0, 2)])

    answer = service.query("kb-1", "Question")

    assert answer.confidence_score is None
    assert answer.confidence_level is None
    assert answer.confidence_unavailable is True


@pytest.mark.parametrize(
    "failure",
    [
        CitationError("citation failed"),
        ConfidenceCalculationError("confidence failed"),
        GenerationError("models", "generation failed"),
    ],
)
def test_downstream_typed_failures_are_not_hidden(failure: Exception) -> None:
    evidence = [_chunk("one", 0.8, 1)]
    generation = FakeGeneration(error=failure, contexts=[])
    service, _, _ = _service(evidence, generation)
    if isinstance(failure, CitationError):
        service.citations.build_sources = lambda _: (_ for _ in ()).throw(failure)
    elif isinstance(failure, ConfidenceCalculationError):
        service.confidence.calculate = lambda _: (_ for _ in ()).throw(failure)

    with pytest.raises(type(failure)):
        service.query("kb-1", "Question")


@pytest.mark.parametrize(
    ("phi3_answer", "mistral_answer", "phi3_failed", "mistral_failed", "failures"),
    [
        ("Phi-3 answer", None, False, True, {"mistral": "MODEL_NOT_AVAILABLE"}),
        (None, "Mistral answer", True, False, {"phi3": "MODEL_NOT_AVAILABLE"}),
    ],
)
def test_partial_model_failure_remains_separate_and_unselected(
    phi3_answer: str | None,
    mistral_answer: str | None,
    phi3_failed: bool,
    mistral_failed: bool,
    failures: dict[str, str],
) -> None:
    answer = Answer(
        "Question",
        "kb-1",
        phi3_answer,
        mistral_answer,
        phi3_failed=phi3_failed,
        mistral_failed=mistral_failed,
        model_status={"failures": failures},
    )
    service, _, _ = _service([_chunk("one", 0.9, 1)], FakeGeneration(answer, contexts=[]))

    result = service.query("kb-1", "Question")

    assert result.phi3_answer == phi3_answer
    assert result.mistral_answer == mistral_answer
    assert result.phi3_failed is phi3_failed
    assert result.mistral_failed is mistral_failed
    assert result.selected is None


def test_both_generation_models_failing_is_not_converted_to_success() -> None:
    service, _, _ = _service(
        [_chunk("one", 0.9, 1)],
        FakeGeneration(error=GenerationError("models", "Both failed"), contexts=[]),
    )

    with pytest.raises(GenerationError):
        service.query("kb-1", "Question")


def test_retrieval_failure_is_propagated_without_generation() -> None:
    retrieval = FakeRetrieval([], [], IndexStaleError("kb-1"))
    generation = FakeGeneration(contexts=[])
    service = ProductRAGService(FakeKnowledgeBases(), retrieval, generation)

    with pytest.raises(IndexStaleError):
        service.query("kb-1", "Question")
    assert generation.contexts == []


def test_citations_cannot_include_excluded_earlier_candidates() -> None:
    final = [_chunk("final", 0.9, 1)]
    service, _, _ = _service(final)

    answer = service.query("kb-1", "Question")

    assert [source.chunk_id for source in answer.sources] == ["final"]
    assert all(source.chunk_id != "earlier-candidate" for source in answer.sources)


def test_real_generation_receives_shared_bounded_context_without_selection() -> None:
    class Client:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def generate(self, model_name: str, prompt: str) -> str:
            self.prompts.append(prompt)
            return model_name

    client = Client()
    generation = ProductGenerationService(
        settings=ProductSettings(generation_context_chars=80),
        client=client,
    )
    evidence = [_chunk("one", 0.8, 1), _chunk("two", 0.7, 2)]
    service, _, _ = _service(evidence, generation)

    answer = service.query("kb-1", "Question")

    assert len(client.prompts) == 2
    assert client.prompts[0] == client.prompts[1]
    assert len(client.prompts[0]) < 500
    assert answer.selected is None

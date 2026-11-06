"""Concrete application-level orchestration for the frozen E5 RAG flow."""

from __future__ import annotations

from securedocai.app.service import (
    GenerationServiceProtocol,
    KnowledgeBaseServiceProtocol,
    RAGServiceProtocol,
    RetrievalServiceProtocol,
)
from securedocai.core.confidence import ConfidenceService
from securedocai.domain.errors import KnowledgeBaseNotReadyError, NoEvidenceError
from securedocai.domain.models import Answer, KnowledgeBaseStatus, ProcessingJob
from securedocai.retrieval.citations import CitationService


class ProductRAGService(RAGServiceProtocol):
    """Compose validated retrieval, Phase 8 evidence services, and generation."""

    def __init__(
        self,
        knowledge_bases: KnowledgeBaseServiceProtocol,
        retrieval: RetrievalServiceProtocol,
        generation: GenerationServiceProtocol,
        confidence: ConfidenceService | None = None,
        citations: CitationService | None = None,
    ) -> None:
        self.knowledge_bases = knowledge_bases
        self.retrieval = retrieval
        self.generation = generation
        self.confidence = confidence or ConfidenceService()
        self.citations = citations or CitationService()

    def query(
        self,
        kb_id: str,
        question: str,
        job: ProcessingJob | None = None,
    ) -> Answer:
        if not question.strip():
            raise ValueError("Query must not be empty.")

        knowledge_base = self.knowledge_bases.get(kb_id)
        if knowledge_base.status is not KnowledgeBaseStatus.READY:
            raise KnowledgeBaseNotReadyError(kb_id, knowledge_base.status.value)

        evidence = self.retrieval.retrieve(kb_id, question, job)
        if not evidence:
            raise NoEvidenceError(kb_id)

        sources = self.citations.build_sources(evidence)
        evidence_confidence = self.confidence.calculate(evidence)
        answer = self.generation.generate(question, evidence, job)
        answer.query = question
        answer.kb_id = kb_id
        answer.sources = sources
        answer.confidence_score = evidence_confidence.score
        answer.confidence_level = evidence_confidence.level
        answer.confidence_unavailable = evidence_confidence.confidence_unavailable
        answer.model_status = {
            **answer.model_status,
            "confidence": evidence_confidence.metadata,
        }
        return answer

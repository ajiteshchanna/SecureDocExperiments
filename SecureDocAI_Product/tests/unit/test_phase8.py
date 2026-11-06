"""Focused Phase 8 confidence and citation service tests."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from securedocai.config import BGE_RERANKER_MODEL_NAME
from securedocai.core.confidence import ConfidenceService
from securedocai.domain.errors import CitationError, ConfidenceCalculationError
from securedocai.domain.models import ConfidenceLevel, ExtractionMethod, RetrievedChunk
from securedocai.retrieval.citations import CitationService


def _evidence(
    score: float,
    *,
    rank: int = 1,
    page: int | None = 3,
    method: ExtractionMethod = ExtractionMethod.TEXT,
    text: str = "Evidence text from the final context.",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chunk-{rank}",
        document_id="document-1",
        kb_id="kb-1",
        text=text,
        display_source="contract.pdf",
        page=page,
        extraction_method=method,
        start_index=0,
        normalized_bge_score=score,
        final_rank=rank,
    )


def test_confidence_is_unavailable_without_positive_scores() -> None:
    result = ConfidenceService().calculate([_evidence(0.0), _evidence(-0.2, rank=2)])

    assert result.confidence_unavailable
    assert result.score is None
    assert result.level is None


@pytest.mark.parametrize(
    ("scores", "expected", "level"),
    [
        ([0.5], 50.0, ConfidenceLevel.MEDIUM),
        ([0.5, 1.0], 75.0, ConfidenceLevel.HIGH),
        ([0.2, 0.3, 0.4], 30.0, ConfidenceLevel.LOW),
    ],
)
def test_confidence_averages_positive_scores_and_applies_thresholds(
    scores: list[float], expected: float, level: ConfidenceLevel
) -> None:
    evidence = [_evidence(score, rank=rank) for rank, score in enumerate(scores, 1)]

    result = ConfidenceService().calculate(evidence)

    assert result.score == expected
    assert result.level is level
    assert result.metadata == {"reranker": BGE_RERANKER_MODEL_NAME}


def test_confidence_uses_only_the_first_three_final_chunks() -> None:
    evidence = [_evidence(0.6, rank=1), _evidence(0.6, rank=2), _evidence(0.6, rank=3)]
    evidence.append(_evidence(0.0, rank=4))

    assert ConfidenceService().calculate(evidence).score == 60.0


def test_confidence_ignores_nonpositive_scores_but_clamps_positive_scores() -> None:
    result = ConfidenceService().calculate([_evidence(1.5), _evidence(-0.5, rank=2)])

    assert result.score == 100.0
    assert result.level is ConfidenceLevel.HIGH


@pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf, None])
def test_confidence_rejects_invalid_or_missing_scores(score: float | None) -> None:
    with pytest.raises(ConfidenceCalculationError):
        ConfidenceService().calculate([_evidence(score)])  # type: ignore[arg-type]


def test_confidence_does_not_depend_on_generation_status() -> None:
    result = ConfidenceService().calculate([_evidence(0.8)])

    assert result.score == 80.0
    assert result.confidence_unavailable is False


def test_citations_preserve_final_evidence_metadata_and_order() -> None:
    evidence = [
        _evidence(0.8, rank=1),
        _evidence(0.4, rank=2, page=None, method=ExtractionMethod.OCR, text="OCR evidence"),
    ]

    sources = CitationService().build_sources(evidence)

    assert [(source.chunk_id, source.final_rank) for source in sources] == [
        ("chunk-1", 1),
        ("chunk-2", 2),
    ]
    assert sources[0].display_filename == "contract.pdf"
    assert sources[0].page == 3
    assert sources[0].extraction_method is ExtractionMethod.TEXT
    assert sources[0].normalized_bge_score == 0.8
    assert sources[1].page is None
    assert sources[1].extraction_method is ExtractionMethod.OCR


def test_citations_bound_preview_without_fabricating_page_metadata() -> None:
    source = CitationService().build_sources([_evidence(0.7, page=None, text="x" * 500)])[0]

    assert source.page is None
    assert len(source.evidence_preview) == CitationService.preview_limit


def test_citations_reject_missing_required_metadata_and_empty_evidence() -> None:
    assert CitationService().build_sources([]) == []
    with pytest.raises(CitationError, match="display filename"):
        CitationService().build_sources([replace(_evidence(0.7), display_source="")])

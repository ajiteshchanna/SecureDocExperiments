"""Evidence-based confidence scoring for final reranked evidence."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from securedocai.config import (
    BGE_RERANKER_MODEL_NAME,
    CONFIDENCE_HIGH_THRESHOLD,
    CONFIDENCE_MEDIUM_THRESHOLD,
)
from securedocai.domain.errors import ConfidenceCalculationError
from securedocai.domain.models import ConfidenceLevel, RetrievedChunk


@dataclass(frozen=True)
class EvidenceConfidence:
    """Evidence confidence independent of either generation model's outcome."""

    score: float | None
    level: ConfidenceLevel | None
    confidence_unavailable: bool
    metadata: dict[str, str]


class ConfidenceService:
    """Calculates the frozen E5 confidence score from final evidence only."""

    def calculate(self, evidence: Sequence[RetrievedChunk]) -> EvidenceConfidence:
        """Return confidence from positive scores among the first three chunks."""
        try:
            scores = [float(chunk.normalized_bge_score) for chunk in evidence[:3]]
        except (TypeError, ValueError) as exc:
            raise ConfidenceCalculationError(
                "Evidence confidence is unavailable because a reranker score is missing.",
                cause=exc,
            ) from exc
        for score in scores:
            if not math.isfinite(score):
                raise ConfidenceCalculationError(
                    "Evidence confidence is unavailable because a reranker score is invalid."
                )

        positive_scores = [score for score in scores if score > 0.0]
        metadata = {"reranker": BGE_RERANKER_MODEL_NAME}
        if not positive_scores:
            return EvidenceConfidence(None, None, True, metadata)

        normalized_mean = min(max(sum(positive_scores) / len(positive_scores), 0.0), 1.0)
        percentage = round(normalized_mean * 100.0, 1)
        if percentage >= CONFIDENCE_HIGH_THRESHOLD:
            level = ConfidenceLevel.HIGH
        elif percentage >= CONFIDENCE_MEDIUM_THRESHOLD:
            level = ConfidenceLevel.MEDIUM
        else:
            level = ConfidenceLevel.LOW
        return EvidenceConfidence(percentage, level, False, metadata)

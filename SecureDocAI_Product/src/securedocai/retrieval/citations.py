"""Citation assembly from final reranked evidence."""

from __future__ import annotations

import math
from collections.abc import Sequence

from securedocai.domain.errors import CitationError
from securedocai.domain.models import RetrievedChunk, Source


class CitationService:
    """Builds bounded source records without inspecting generated answers."""

    preview_limit = 200

    def build_sources(self, evidence: Sequence[RetrievedChunk]) -> list[Source]:
        """Convert final evidence into sources in the supplied rank order."""
        sources: list[Source] = []
        for chunk in evidence:
            self._validate(chunk)
            sources.append(
                Source(
                    document_id=chunk.document_id,
                    chunk_id=chunk.chunk_id,
                    display_filename=chunk.display_source,
                    page=chunk.page,
                    extraction_method=chunk.extraction_method,
                    final_rank=chunk.final_rank,
                    normalized_bge_score=chunk.normalized_bge_score,
                    evidence_preview=chunk.text.strip()[: self.preview_limit],
                )
            )
        return sources

    def _validate(self, chunk: RetrievedChunk) -> None:
        if not chunk.document_id or not chunk.chunk_id or not chunk.kb_id:
            raise CitationError("Final evidence is missing required identity metadata.")
        if not chunk.display_source:
            raise CitationError("Final evidence is missing the display filename.")
        if not chunk.text.strip():
            raise CitationError("Final evidence is missing the evidence text.")
        if chunk.final_rank < 1:
            raise CitationError("Final evidence has an invalid rank.")
        try:
            score = float(chunk.normalized_bge_score)
        except (TypeError, ValueError) as exc:
            raise CitationError("Final evidence is missing a valid reranker score.", exc) from exc
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise CitationError("Final evidence has an invalid normalized reranker score.")

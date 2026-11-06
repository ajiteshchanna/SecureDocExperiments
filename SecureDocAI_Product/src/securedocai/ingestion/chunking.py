"""Frozen E5 legal-aware chunking without LangChain dependencies."""

from __future__ import annotations

from dataclasses import dataclass

from securedocai.config import CHUNK_OVERLAP, CHUNK_SIZE
from securedocai.domain.models import ExtractionMethod
from securedocai.ingestion.loaders import ExtractedPage

_LEGAL_SEPARATORS = (
    "\nARTICLE ",
    "\nArticle ",
    "\nSECTION ",
    "\nSection ",
    "\nCLAUSE ",
    "\nClause ",
    "\nSCHEDULE ",
    "\nSchedule ",
    "\nAMENDMENT ",
    "\nAmendment ",
    "\nPART ",
    "\nPart ",
    "\nCHAPTER ",
    "\nChapter ",
    "\n\n",
    "\n",
    ". ",
    "! ",
    "? ",
    "; ",
    ", ",
    " ",
    "",
)


@dataclass(frozen=True)
class ChunkDraft:
    """Chunk text and source offset before a domain Chunk receives its UUID."""

    text: str
    page: int | None
    extraction_method: ExtractionMethod
    start_index: int


def chunk_pages(pages: list[ExtractedPage]) -> list[ChunkDraft]:
    """Split pages in deterministic input order using frozen 800/150 settings."""
    chunks: list[ChunkDraft] = []
    for page in pages:
        text = page.text.strip()
        if not text:
            continue
        for start, chunk_text in _split(text):
            chunks.append(
                ChunkDraft(
                    text=chunk_text,
                    page=page.page,
                    extraction_method=page.extraction_method,
                    start_index=start,
                )
            )
    return chunks


def _split(text: str) -> list[tuple[int, str]]:
    if len(text) <= CHUNK_SIZE:
        return [(0, text)]
    results: list[tuple[int, str]] = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            boundary = _best_boundary(text, start, end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            leading = len(text[start:end]) - len(text[start:end].lstrip())
            results.append((start + leading, piece))
        if end >= len(text):
            break
        next_start = max(start + 1, end - CHUNK_OVERLAP)
        start = next_start
    return results


def _best_boundary(text: str, start: int, end: int) -> int:
    window = text[start:end]
    for separator in _LEGAL_SEPARATORS:
        position = window.rfind(separator)
        if position > 0:
            return start + position + len(separator)
    return end

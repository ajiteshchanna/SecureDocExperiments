"""Deterministic grounded prompt and context assembly."""

from __future__ import annotations

from securedocai.domain.models import RetrievedChunk


def build_prompt(query: str, chunks: list[RetrievedChunk], max_chars: int = 6000) -> str:
    if not query.strip():
        raise ValueError("Query must not be empty.")
    if max_chars <= 0:
        raise ValueError("Context budget must be positive.")
    sections: list[str] = []
    seen: set[str] = set()
    used = 0
    for chunk in chunks:
        if chunk.chunk_id in seen:
            continue
        source = (
            f"{chunk.display_source}, page {chunk.page}"
            if chunk.page is not None
            else chunk.display_source
        )
        section = f"[Source: {source} | Chunk: {chunk.chunk_id}]\n{chunk.text.strip()}"
        if not chunk.text.strip():
            continue
        remaining = max_chars - used
        if remaining <= 0:
            break
        if len(section) > remaining:
            section = section[:remaining]
        sections.append(section)
        seen.add(chunk.chunk_id)
        used += len(section)
    context = "\n\n".join(sections) or "[No retrieved context was supplied.]"
    return (
        "SYSTEM INSTRUCTIONS:\n"
        "Answer the question using only the retrieved context. "
        "Do not invent facts. If the context is insufficient, say that the "
        "available documents do not provide sufficient information.\n\n"
        f"RETRIEVED CONTEXT:\n{context}\n\n"
        f"USER QUESTION:\n{query.strip()}\n\n"
        "ANSWER:"
    )

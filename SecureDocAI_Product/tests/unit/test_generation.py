"""Phase-generation tests using a mocked local Ollama boundary."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from securedocai.config import ProductSettings
from securedocai.domain.errors import (
    GenerationError,
    ModelNotAvailableError,
    OllamaUnavailableError,
)
from securedocai.domain.models import ExtractionMethod, RetrievedChunk
from securedocai.generation.prompt import build_prompt
from securedocai.generation.service import ProductGenerationService


def _chunk(chunk_id: str = "chunk-1", text: str = "The station opens at 6 AM.") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="document-1",
        kb_id="kb-1",
        text=text,
        display_source="railway.txt",
        page=1,
        extraction_method=ExtractionMethod.TEXT,
        start_index=0,
        normalized_bge_score=1.0,
        final_rank=1,
    )


@dataclass
class FakeClient:
    calls: list[tuple[str, str]]

    def generate(self, model_name: str, prompt: str) -> str:
        self.calls.append((model_name, prompt))
        return f"{model_name} answer"


def test_prompt_orders_context_and_removes_duplicate_chunks() -> None:
    prompt = build_prompt("When does it open?", [_chunk(), _chunk(), _chunk("chunk-2", "Second")])
    assert prompt.index("The station opens") < prompt.index("Second")
    assert prompt.count("chunk-1") == 1
    assert "SYSTEM INSTRUCTIONS:" in prompt
    assert "RETRIEVED CONTEXT:" in prompt
    assert "USER QUESTION:" in prompt


def test_generation_returns_separate_outputs_and_shared_prompt() -> None:
    client = FakeClient([])
    service = ProductGenerationService(
        ProductSettings(generation_context_chars=1000),
        client,
    )

    answer = service.generate("When does it open?", [_chunk()])

    assert answer.phi3_answer == "phi3 answer"
    assert answer.mistral_answer == "mistral answer"
    assert answer.selected is None
    assert answer.kb_id == "kb-1"
    assert len(client.calls) == 2
    assert client.calls[0][1] == client.calls[1][1]


def test_partial_model_failure_is_explicit() -> None:
    class PartialClient(FakeClient):
        def generate(self, model_name: str, prompt: str) -> str:
            self.calls.append((model_name, prompt))
            if model_name == "mistral":
                raise ModelNotAvailableError(model_name)
            return "phi3 answer"

    answer = ProductGenerationService(client=PartialClient([])).generate("Q", [_chunk()])

    assert answer.phi3_answer == "phi3 answer"
    assert answer.mistral_answer is None
    assert answer.mistral_failed is True
    assert answer.model_status == {"failures": {"mistral": "MODEL_NOT_AVAILABLE"}}


@pytest.mark.parametrize("client_error", [OllamaUnavailableError("http://localhost:11434")])
def test_both_model_failure_is_typed(client_error: GenerationError) -> None:
    class FailingClient:
        def generate(self, model_name: str, prompt: str) -> str:
            raise client_error

    with pytest.raises(GenerationError, match="Both configured"):
        ProductGenerationService(client=FailingClient()).generate("Q", [_chunk()])


def test_invalid_context_is_rejected() -> None:
    with pytest.raises(ValueError, match="one Knowledge Base"):
        ProductGenerationService(client=FakeClient([])).generate(
            "Q",
            [_chunk(), RetrievedChunk(
                chunk_id="other",
                document_id="d",
                kb_id="kb-2",
                text="Other",
                display_source="other.txt",
                page=None,
                extraction_method=ExtractionMethod.TEXT,
                start_index=0,
                normalized_bge_score=1.0,
                final_rank=2,
            )],
        )
